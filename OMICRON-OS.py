"""Omicron OS Pro — capture vocale passive et mémoire sémantique augmentée.

Pipeline : micro (fréquence native quelconque) -> rééchantillonnage dynamique
vers 16 kHz -> détection d'activité vocale (WebRTC VAD) -> transcription
(Groq Whisper) -> triage sémantique (Groq Llama 3.3) -> indexation vectorielle
(Qdrant local) -> interface CustomTkinter.

Diagnostic intégré : VU-mètre temps réel, compteurs de trames analysées/voix
détectée (thread-safe, réinitialisés à chaque session), logs explicites de
début/fin de phrase détectée par le VAD, et un test direct (sans VAD) qui
enregistre quelques secondes et les transcrit immédiatement.

Robustesse audio : le flux d'entrée est utilisé en mode callback (et non en
lecture bloquante `stream.read()`), donc les surcharges (overflow) sont déjà
signalées sans exception via `status.input_overflow` — mais un pic sonore
brutal (cri, choc sur le micro) peut produire des échantillons non finis
(NaN/Inf) selon les pilotes. Toute la chaîne (capture, rééchantillonnage,
calcul RMS, VAD) est donc systématiquement assainie (`nan_to_num` + clipping)
et le callback audio n'est JAMAIS autorisé à laisser fuiter une exception,
pour qu'un pic sonore ne puisse plus jamais figer l'application.
"""

from __future__ import annotations

import json
import logging
import os
import queue
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from io import BytesIO
from math import gcd
from typing import Any, Deque, Optional

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
logging.getLogger("huggingface_hub").setLevel(logging.ERROR)

import customtkinter as ctk  # noqa: E402
import numpy as np  # noqa: E402
import sounddevice as sd  # noqa: E402
import webrtcvad  # noqa: E402
from dotenv import load_dotenv  # noqa: E402
from groq import Groq  # noqa: E402
from qdrant_client import QdrantClient  # noqa: E402
from qdrant_client.models import Distance, PointStruct, VectorParams  # noqa: E402
from scipy.io import wavfile  # noqa: E402
from scipy.signal import resample_poly  # noqa: E402
from sentence_transformers import SentenceTransformer  # noqa: E402
from tkinter import filedialog  # noqa: E402

load_dotenv()

logger = logging.getLogger("omicron")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

# ══════════════════════════ CONSTANTES ══════════════════════════
QDRANT_DB_PATH = "./qdrant_storage"
COLLECTION_NAME = "omicron_memories"
EMBED_MODEL_NAME = "all-MiniLM-L6-v2"
EMBED_DIM = 384

TARGET_RATE = 16000  # Fréquence exigée par WebRTC VAD et Whisper
FRAME_MS = 30  # WebRTC VAD exige strictement 10, 20 ou 30 ms
FRAME_SAMPLES_16K = int(TARGET_RATE * FRAME_MS / 1000)  # 480 échantillons

SILENCE_HANGOVER_MS = 700  # Silence toléré avant de couper la phrase
MIN_SEGMENT_MS = 600  # Filtre les segments trop courts (bruits parasites)
MAX_SEGMENT_MS = 25000  # Coupe forcée avant l'envoi à Whisper (limite API)
PRE_BUFFER_FRAMES = max(1, int(350 / FRAME_MS))  # ~350 ms de pré-attaque

FALLBACK_SAMPLERATE = 48000.0  # Utilisé uniquement si la détection échoue
GROQ_MAX_RETRIES = 3
GROQ_RETRY_BACKOFF_S = 1.5

# Taille de bloc de capture native : ~100 ms. Paramètre clé qui évite le bug
# de "capture silencieuse" décrit dans StreamResampler plus bas.
CAPTURE_BLOCK_SECONDS = 0.1
LEVEL_PUSH_INTERVAL_S = 0.15  # Fréquence d'envoi du niveau audio vers l'UI

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")


# ══════════════════════════ MÉMOIRE VECTORIELLE ══════════════════════════
class QdrantMemoryCore:
    """Encapsule l'accès à la collection Qdrant embarquée (mode local, sans serveur)."""

    def __init__(self, path: str = QDRANT_DB_PATH, collection: str = COLLECTION_NAME) -> None:
        self.collection = collection
        self.client = QdrantClient(path=path)
        self.lock = threading.Lock()
        self._init_collection()

    def _init_collection(self) -> None:
        with self.lock:
            try:
                names = [c.name for c in self.client.get_collections().collections]
            except Exception as exc:
                logger.error("Impossible de lister les collections Qdrant : %s", exc)
                names = []
            if self.collection not in names:
                self.client.create_collection(
                    collection_name=self.collection,
                    vectors_config=VectorParams(size=EMBED_DIM, distance=Distance.COSINE),
                )

    def count(self) -> int:
        with self.lock:
            try:
                return self.client.count(self.collection, exact=True).count
            except Exception as exc:
                logger.warning("Comptage Qdrant indisponible : %s", exc)
                return 0

    def add_memory(
        self,
        vector: list[float],
        content: str,
        category: str,
        keywords: list[str],
        raw_text: str,
    ) -> bool:
        """Insère un souvenir. Retourne False en cas d'échec (sans lever d'exception)."""
        payload = {
            "content": content,
            "category": category,
            "keywords": keywords,
            "raw_text": raw_text,
            "timestamp": datetime.now().isoformat(),
        }
        with self.lock:
            try:
                self.client.upsert(
                    collection_name=self.collection,
                    points=[
                        PointStruct(
                            id=str(uuid.uuid4()),
                            vector=[float(x) for x in vector],
                            payload=payload,
                        )
                    ],
                )
                return True
            except Exception as exc:
                logger.error("Échec d'insertion Qdrant : %s", exc)
                return False

    def search_semantic(self, query_vector: list[float], k: int = 3) -> list[dict[str, Any]]:
        """Recherche par similarité cosinus, avec repli manuel en NumPy si l'API échoue."""
        with self.lock:
            try:
                results = self.client.query_points(
                    collection_name=self.collection,
                    query=[float(x) for x in query_vector],
                    limit=k,
                ).points
                return [self._fmt(r.payload, r.score) for r in results]
            except Exception as exc:
                logger.warning("Recherche native Qdrant en échec, repli NumPy : %s", exc)

            try:
                records, _ = self.client.scroll(self.collection, with_vectors=True, limit=10000)
                if not records:
                    return []
                query_arr = np.asarray(query_vector, dtype=np.float32)
                query_norm = np.linalg.norm(query_arr) or 1.0
                scored: list[tuple[float, Any]] = []
                for rec in records:
                    if rec.vector is None:
                        continue
                    vec = np.asarray(rec.vector, dtype=np.float32)
                    vec_norm = np.linalg.norm(vec) or 1.0
                    similarity = float(np.dot(query_arr, vec) / (query_norm * vec_norm))
                    scored.append((similarity, rec))
                scored.sort(key=lambda item: item[0], reverse=True)
                return [self._fmt(rec.payload, score) for score, rec in scored[:k]]
            except Exception as exc:
                logger.error("Repli NumPy également en échec : %s", exc)
                return []

    def export_all(self, path: str) -> int:
        with self.lock:
            records, _ = self.client.scroll(self.collection, with_vectors=False, limit=100000)
        data = [r.payload for r in records]
        data.sort(key=lambda p: p.get("timestamp", ""))
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        return len(data)

    @staticmethod
    def _fmt(payload: dict[str, Any], score: float) -> dict[str, Any]:
        return {
            "content": payload.get("content", ""),
            "category": payload.get("category", "general"),
            "keywords": payload.get("keywords", []),
            "raw_text": payload.get("raw_text", ""),
            "timestamp": payload.get("timestamp", ""),
            "similarity": score,
        }


# ══════════════════════════ PÉRIPHÉRIQUES & REESAMPLING DYNAMIQUE ══════════════════════════
def list_input_devices() -> list[tuple[int, str]]:
    """Retourne la liste (index, nom) des périphériques d'entrée disponibles."""
    try:
        devices = sd.query_devices()
    except Exception as exc:
        logger.warning("Impossible d'énumérer les périphériques audio : %s", exc)
        return []
    return [
        (idx, dev.get("name", f"Périphérique {idx}"))
        for idx, dev in enumerate(devices)
        if dev.get("max_input_channels", 0) > 0
    ]


def detect_input_samplerate(device: Optional[int] = None) -> float:
    """Interroge le périphérique d'entrée (par défaut ou explicitement choisi) pour
    connaître sa fréquence native réelle. Ne suppose jamais 44100 Hz ni 48000 Hz :
    la valeur est lue dynamiquement, avec un repli sûr uniquement si la détection échoue."""
    try:
        info = sd.query_devices(device, kind="input") if device is None else sd.query_devices(device)
        rate = float(info["default_samplerate"])
        if rate <= 0:
            raise ValueError("Fréquence native invalide (<= 0)")
        return rate
    except Exception as exc:
        logger.warning(
            "Détection de la fréquence native impossible (%s) — repli sur %.0f Hz",
            exc,
            FALLBACK_SAMPLERATE,
        )
        return FALLBACK_SAMPLERATE


def compute_resample_ratio(native_rate: float, target_rate: int = TARGET_RATE) -> tuple[int, int]:
    """Calcule le couple (up, down) irréductible pour `resample_poly`, quelle que
    soit la fréquence native (44100, 48000, 96000, ou toute autre valeur)."""
    native_int = int(round(native_rate))
    common = gcd(target_rate, native_int)
    return target_rate // common, native_int // common


def _sanitize_audio(audio: np.ndarray, clip: float = 1.0) -> np.ndarray:
    """Neutralise NaN/Inf et écrête l'amplitude. Appelé à chaque étage du
    pipeline audio pour qu'un pic sonore brutal (cri, choc sur le micro) ou un
    glitch de pilote ne puisse jamais introduire de valeur non finie qui
    contaminerait durablement les calculs en aval (RMS, VAD, tampon de
    rééchantillonnage)."""
    clean = np.nan_to_num(audio, nan=0.0, posinf=clip, neginf=-clip)
    return np.clip(clean, -clip, clip)


class StreamResampler:
    """Rééchantillonne un flux continu vers TARGET_RATE et restitue des trames
    de taille fixe (FRAME_SAMPLES_16K).

    Point important (source d'un bug silencieux corrigé ici) : `resample_poly`
    applique un filtre FIR anti-repliement dont la longueur dépend du ratio
    up/down. S'il est appelé sur des blocs natifs TROP PETITS (par exemple les
    micro-blocs que certains pilotes audio renvoient quand `blocksize=0`), les
    effets de bord du filtre dominent le signal utile : le flux 16 kHz obtenu
    devient quasi nul en amplitude et le VAD ne détecte plus rien, sans la
    moindre exception. La capture impose donc un `blocksize` natif explicite
    d'environ 100 ms. Par ailleurs, le tampon interne (`_pending`) est
    systématiquement assaini : sans cela, un seul échantillon NaN produit par
    un pic sonore extrême resterait piégé dans le tampon et contaminerait tous
    les calculs suivants indéfiniment — c'est ce qui provoquait le figement de
    l'interface (niveau audio bloqué) lors d'un bruit fort soudain.
    """

    def __init__(self, native_rate: float) -> None:
        self.up, self.down = compute_resample_ratio(native_rate)
        self._pending = np.empty(0, dtype=np.float32)

    def push(self, native_chunk: np.ndarray) -> list[np.ndarray]:
        """Ajoute un bloc audio natif et retourne la liste des trames 16 kHz
        complètes (480 échantillons) désormais disponibles."""
        if native_chunk.size:
            resampled = resample_poly(native_chunk, self.up, self.down).astype(np.float32)
            resampled = _sanitize_audio(resampled)
            self._pending = np.concatenate((self._pending, resampled))

        frames: list[np.ndarray] = []
        while self._pending.size >= FRAME_SAMPLES_16K:
            frames.append(self._pending[:FRAME_SAMPLES_16K])
            self._pending = self._pending[FRAME_SAMPLES_16K:]
        return frames


def _dbfs(audio: np.ndarray) -> float:
    """Niveau RMS en dBFS (0 dB = pleine échelle). Toujours une valeur finie :
    retourne -90 dB (silence numérique) en cas de signal vide ou non fini."""
    if audio.size == 0:
        return -90.0
    rms = float(np.sqrt(np.mean(np.square(audio))))
    if not np.isfinite(rms) or rms <= 0:
        return -90.0
    return 20.0 * np.log10(rms)


# ══════════════════════════ CAPTURE AUDIO (VAD) ══════════════════════════
@dataclass
class _SegmentState:
    frames: list[np.ndarray] = field(default_factory=list)
    duration_ms: int = 0
    silence_ms: int = 0
    speaking: bool = False


@dataclass
class _DiagnosticStats:
    """Compteurs de diagnostic d'une session d'écoute. Une instance neuve est
    créée à chaque appel de `audio_capture_thread`, donc toujours remise à
    zéro proprement au lancement d'une nouvelle session."""

    frames_total: int = 0
    frames_voice: int = 0
    last_level_push: float = 0.0
    vad_error_reported: bool = False
    callback_error_reported: bool = False


def audio_capture_thread(
    stop_evt: threading.Event,
    audio_q: "queue.Queue[np.ndarray | str]",
    status_q: "queue.Queue[dict[str, Any]]",
    device: Optional[int] = None,
) -> None:
    """Capte le micro à sa fréquence native réelle (détectée dynamiquement),
    rééchantillonne vers 16 kHz et segmente la parole via WebRTC VAD.

    Émet en continu vers `status_q` un niveau audio (dBFS) et des compteurs de
    trames analysées / voix détectée (remis à zéro à chaque session, mis à
    jour de façon thread-safe), ainsi que des logs explicites de début/fin de
    phrase détectée. Le callback audio n'est jamais autorisé à laisser fuiter
    une exception : tout pic sonore ou glitch est absorbé sans jamais
    interrompre le flux ni geler l'application.
    """
    native_rate = detect_input_samplerate(device)
    status_q.put({"type": "info", "msg": f"Périphérique d'entrée détecté à {native_rate:.0f} Hz."})

    # Bloc natif d'environ 100 ms : assez grand pour que le filtre FIR de
    # resample_poly ne soit pas dominé par ses effets de bord (voir StreamResampler).
    capture_blocksize = max(int(native_rate * CAPTURE_BLOCK_SECONDS), 256)

    resampler = StreamResampler(native_rate)
    vad = webrtcvad.Vad(2)  # Mode 2 : bon compromis voix/bruit ambiant
    state = _SegmentState()
    stats = _DiagnosticStats()  # Nouvelle instance à chaque session -> compteurs à zéro
    pre_buffer: Deque[np.ndarray] = deque(maxlen=PRE_BUFFER_FRAMES)
    audio_lock = threading.Lock()
    stats_lock = threading.Lock()

    def flush(reason: str = "silence") -> None:
        """Termine le segment courant. Si une phrase valide a été capturée,
        l'envoie à la file de transcription et notifie l'UI du motif exact
        (silence détecté ou durée maximale atteinte)."""
        with audio_lock:
            sent = False
            if state.duration_ms >= MIN_SEGMENT_MS and state.frames:
                audio_arr = _sanitize_audio(np.concatenate(state.frames))

                # Contrôle de gain automatique — réamplifie les voix faibles
                peak = float(np.max(np.abs(audio_arr))) if audio_arr.size else 0.0
                if 0 < peak < 0.5:
                    gain = min(0.5 / peak, 4.0)
                    audio_arr = _sanitize_audio(audio_arr * gain)

                audio_q.put(audio_arr)
                sent = True

            state.frames.clear()
            state.duration_ms = 0
            state.silence_ms = 0
            state.speaking = False
            pre_buffer.clear()

        if sent:
            if reason == "max_duration":
                status_q.put(
                    {"type": "vad_log", "text": "[INFO] ⏳ Durée maximale atteinte, envoi à l'API pour transcription..."}
                )
            else:
                status_q.put(
                    {"type": "vad_log", "text": "[INFO] ⏳ Silence détecté, envoi à l'API pour transcription..."}
                )

    def handle_frame(frame: np.ndarray) -> None:
        frame_clipped = np.clip(frame, -1.0, 1.0)
        pcm_bytes = (frame_clipped * 32767.0).astype(np.int16).tobytes()
        try:
            is_voice = vad.is_speech(pcm_bytes, TARGET_RATE)
        except Exception as exc:
            # Ne JAMAIS avaler cette erreur en silence : une exception VAD non
            # signalée donnerait l'impression que "le VAD ne se déclenche
            # jamais" alors qu'il plante à chaque trame.
            if not stats.vad_error_reported:
                status_q.put({"type": "error", "msg": f"Erreur WebRTC VAD (trames ignorées ensuite) : {exc}"})
                stats.vad_error_reported = True
            is_voice = False

        with stats_lock:
            stats.frames_total += 1
            if is_voice:
                stats.frames_voice += 1

        with audio_lock:
            if not state.speaking:
                pre_buffer.append(frame.copy())

            just_started = False
            if is_voice:
                if not state.speaking:
                    state.speaking = True
                    just_started = True
                    # Injection du pré-buffer : préserve l'attaque du premier mot
                    for prev_frame in pre_buffer:
                        state.frames.append(prev_frame)
                        state.duration_ms += FRAME_MS
                    pre_buffer.clear()

                state.silence_ms = 0
                state.frames.append(frame)
                state.duration_ms += FRAME_MS
                reached_max = state.duration_ms >= MAX_SEGMENT_MS
            else:
                reached_max = False
                if state.speaking:
                    state.silence_ms += FRAME_MS
                    state.frames.append(frame)
                    state.duration_ms += FRAME_MS

        if just_started:
            status_q.put({"type": "vad_log", "text": "[INFO] 🎤 Début de phrase détecté, enregistrement..."})
        if reached_max:
            flush(reason="max_duration")
        elif state.speaking and not is_voice and state.silence_ms >= SILENCE_HANGOVER_MS:
            flush(reason="silence")

    def callback(indata: np.ndarray, frames: int, time_info: Any, status: sd.CallbackFlags) -> None:
        # Ce callback ne doit JAMAIS laisser fuiter d'exception : un pic
        # sonore brutal, un xrun, ou un échantillon corrompu par le pilote ne
        # doit jamais interrompre le flux ni geler l'application.
        try:
            if status:
                if status.input_overflow:
                    status_q.put(
                        {"type": "warning", "msg": "Saturation du tampon audio (overflow) — signal ignoré, capture non interrompue."}
                    )
                if status.input_underflow:
                    status_q.put({"type": "warning", "msg": "Sous-alimentation du tampon audio (underflow)."})

            raw = _sanitize_audio(np.asarray(indata[:, 0], dtype=np.float32))
            resampled_frames = resampler.push(raw)

            # Niveau audio + compteurs, décorrélés du VAD : preuve visuelle que
            # le micro est bien capté, même si le VAD ne se déclenche jamais.
            now = time.monotonic()
            if resampled_frames and (now - stats.last_level_push) >= LEVEL_PUSH_INTERVAL_S:
                level_chunk = np.concatenate(resampled_frames)
                with stats_lock:
                    frames_total_snapshot = stats.frames_total
                    frames_voice_snapshot = stats.frames_voice
                status_q.put(
                    {
                        "type": "level",
                        "dbfs": _dbfs(level_chunk),
                        "frames_total": frames_total_snapshot,
                        "frames_voice": frames_voice_snapshot,
                    }
                )
                stats.last_level_push = now

            for frame in resampled_frames:
                handle_frame(frame)
        except Exception as exc:
            # Un pic sonore extrême (cri, choc sur le micro) ou un glitch de
            # pilote ne doit jamais faire planter/geler l'application : on
            # journalise une fois puis on ignore silencieusement la suite.
            if not stats.callback_error_reported:
                status_q.put(
                    {"type": "error", "msg": f"🚨 Pic sonore ou glitch audio absorbé, capture non interrompue : {exc}"}
                )
                stats.callback_error_reported = True

    try:
        with sd.InputStream(
            samplerate=native_rate,
            channels=1,
            callback=callback,
            dtype="float32",
            device=device,
            blocksize=capture_blocksize,
            latency="low",
        ):
            while not stop_evt.is_set():
                time.sleep(0.05)
            flush()
    except Exception as exc:
        audio_q.put(f"ERROR: Capture audio impossible ({exc})")


def quick_diagnostic_thread(
    groq_key: str,
    device: Optional[int],
    result_q: "queue.Queue[dict[str, Any]]",
    duration_s: float = 4.0,
) -> None:
    """Test direct, sans VAD ni triage : enregistre `duration_s` secondes brutes,
    affiche le niveau crête capté, puis transcrit directement via Whisper.

    Sert à isoler la cause d'un problème de capture : si le niveau crête est
    quasi nul, le problème est en amont (micro/permissions/pilote) ; s'il est
    correct mais qu'aucun texte n'est produit, le problème vient de Groq.
    """
    try:
        native_rate = detect_input_samplerate(device)
        result_q.put(
            {"type": "info", "msg": f"🧪 Test direct : enregistrement de {duration_s:.0f}s à {native_rate:.0f} Hz…"}
        )

        native_chunks: list[np.ndarray] = []

        def cb(indata: np.ndarray, frames: int, time_info: Any, status: sd.CallbackFlags) -> None:
            try:
                native_chunks.append(_sanitize_audio(np.asarray(indata[:, 0], dtype=np.float32)))
            except Exception:
                pass  # Un glitch ponctuel ne doit pas interrompre le test.

        with sd.InputStream(samplerate=native_rate, channels=1, callback=cb, dtype="float32", device=device):
            time.sleep(duration_s)

        raw_native = np.concatenate(native_chunks) if native_chunks else np.empty(0, dtype=np.float32)
        resampler = StreamResampler(native_rate)
        chunks = resampler.push(raw_native)
        audio_16k = np.concatenate(chunks) if chunks else np.empty(0, dtype=np.float32)

        peak = float(np.max(np.abs(audio_16k))) if audio_16k.size else 0.0
        dbfs = _dbfs(audio_16k)
        if peak < 0.01:
            result_q.put(
                {
                    "type": "error",
                    "msg": (
                        f"🧪 Niveau crête quasi nul ({peak:.4f}, {dbfs:.1f} dBFS) — "
                        "le micro ne capte rien : vérifiez le périphérique sélectionné, "
                        "les permissions micro du système, et le volume d'entrée."
                    ),
                }
            )
            return

        result_q.put({"type": "info", "msg": f"🧪 Signal capté : crête {peak:.3f} ({dbfs:.1f} dBFS). Transcription…"})

        buf = BytesIO()
        audio_int16 = (np.clip(audio_16k, -1.0, 1.0) * 32767.0).astype(np.int16)
        wavfile.write(buf, TARGET_RATE, audio_int16)

        client = Groq(api_key=groq_key)
        text = _transcribe_with_retry(client, buf.getvalue())
        if text:
            result_q.put({"type": "transcript", "text": f"🧪 [TEST DIRECT — sans VAD] {text}"})
        else:
            result_q.put({"type": "error", "msg": "🧪 Le micro capte un signal mais Whisper n'a rien retourné."})
    except Exception as exc:
        result_q.put({"type": "error", "msg": f"🧪 Test direct échoué : {exc}"})


# ══════════════════════════ PIPELINE IA (STT + TRIAGE + EMBEDDING) ══════════════════════════
def _transcribe_with_retry(client: Groq, wav_bytes: bytes) -> Optional[str]:
    """Appelle Whisper via Groq avec relances exponentielles sur erreur réseau/API."""
    last_exc: Optional[Exception] = None
    for attempt in range(1, GROQ_MAX_RETRIES + 1):
        try:
            result = client.audio.transcriptions.create(
                model="whisper-large-v3-turbo",
                file=("audio.wav", wav_bytes, "audio/wav"),
                language="fr",
            )
            return result.text.strip()
        except Exception as exc:
            last_exc = exc
            logger.warning("Transcription Groq échouée (tentative %d/%d) : %s", attempt, GROQ_MAX_RETRIES, exc)
            time.sleep(GROQ_RETRY_BACKOFF_S * attempt)
    logger.error("Transcription abandonnée après %d tentatives : %s", GROQ_MAX_RETRIES, last_exc)
    return None


def _triage_with_retry(client: Groq, prompt: str) -> Optional[dict[str, Any]]:
    """Appelle Llama 3.3 pour structurer la phrase en JSON, avec relances et
    validation stricte du schéma retourné."""
    last_exc: Optional[Exception] = None
    for attempt in range(1, GROQ_MAX_RETRIES + 1):
        try:
            raw = client.chat.completions.create(
                model="llama-3.3-70b-versatile",
                messages=[
                    {"role": "system", "content": "Tu structures la mémoire d'Omicron OS en JSON strict."},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.1,
                response_format={"type": "json_object"},
            ).choices[0].message.content
            meta = json.loads(raw)
            if not isinstance(meta, dict) or "important" not in meta:
                raise ValueError(f"Schéma JSON inattendu : {raw!r}")
            return meta
        except Exception as exc:
            last_exc = exc
            logger.warning("Triage Groq échoué (tentative %d/%d) : %s", attempt, GROQ_MAX_RETRIES, exc)
            time.sleep(GROQ_RETRY_BACKOFF_S * attempt)
    logger.error("Triage abandonné après %d tentatives : %s", GROQ_MAX_RETRIES, last_exc)
    return None


def processing_pipeline_thread(
    groq_key: str,
    stop_evt: threading.Event,
    audio_q: "queue.Queue[np.ndarray | str]",
    result_q: "queue.Queue[dict[str, Any]]",
    core: QdrantMemoryCore,
    embed_model: SentenceTransformer,
) -> None:
    """Consomme les segments vocaux, les transcrit, les trie sémantiquement et
    indexe les informations jugées importantes dans Qdrant."""
    try:
        groq_client = Groq(api_key=groq_key)
    except Exception as exc:
        result_q.put({"type": "error", "msg": f"Initialisation de Groq impossible : {exc}"})
        return

    ctx_window: list[str] = []

    while not stop_evt.is_set() or not audio_q.empty():
        try:
            chunk = audio_q.get(timeout=1.0)
        except queue.Empty:
            continue

        if isinstance(chunk, str) and chunk.startswith("ERROR:"):
            result_q.put({"type": "error", "msg": chunk})
            break

        try:
            buf = BytesIO()
            audio_int16 = (np.clip(chunk, -1.0, 1.0) * 32767.0).astype(np.int16)
            wavfile.write(buf, TARGET_RATE, audio_int16)

            text = _transcribe_with_retry(groq_client, buf.getvalue())
            if not text or len(text) <= 4:
                continue

            timestamp = datetime.now().strftime("%H:%M:%S")
            result_q.put({"type": "transcript", "text": f"[{timestamp}] {text}"})

            prompt = (
                f"CONTEXTE RÉCENT : {' | '.join(ctx_window)}\n"
                f"NOUVELLE PHRASE : {text}\n\n"
                "Analyse cette phrase. Si elle contient une information factuelle, un souvenir, "
                "une idée, une tâche ou une donnée réutilisable à long terme, 'important': true. "
                "Sinon (bruit, salutation, phrase incomplète), 'important': false.\n"
                "Réponds STRICTEMENT en JSON :\n"
                '{"important": true|false, "category": "travail|personnel|idee|rappel|general", '
                '"reformulation": "résumé clair à la première personne", "keywords": ["mot1","mot2"]}'
            )
            meta = _triage_with_retry(groq_client, prompt)
            ctx_window = (ctx_window + [text[:100]])[-3:]

            if meta and meta.get("important") and meta.get("reformulation"):
                dense = meta["reformulation"]
                category = meta.get("category", "general")
                keywords = meta.get("keywords", [])
                embedding = embed_model.encode(dense).tolist()
                if core.add_memory(embedding, dense, category, keywords, text):
                    result_q.put(
                        {
                            "type": "memory",
                            "text": f"[{timestamp}] [{category.upper()}] {dense} (Clés: {', '.join(keywords)})",
                        }
                    )
                else:
                    result_q.put({"type": "error", "msg": "Échec d'enregistrement en mémoire (Qdrant)."})
        except Exception as exc:
            result_q.put({"type": "error", "msg": f"Erreur pipeline : {exc}"})


# ══════════════════════════ INTERFACE GRAPHIQUE ══════════════════════════
class OmicronProApp(ctk.CTk):
    """Fenêtre principale : capture temps réel, recherche sémantique, configuration."""

    def __init__(self) -> None:
        super().__init__()
        self.title("Omicron OS Pro (Moteur VAD adaptatif)")
        self.geometry("1080x800")
        self.protocol("WM_DELETE_WINDOW", self.on_closing)

        self.core = QdrantMemoryCore()
        self.embed_model = SentenceTransformer(EMBED_MODEL_NAME)

        self.audio_q: "queue.Queue[np.ndarray | str]" = queue.Queue()
        self.result_q: "queue.Queue[dict[str, Any]]" = queue.Queue()
        self.stop_evt = threading.Event()
        self.audio_thread: Optional[threading.Thread] = None
        self.pipeline_thread: Optional[threading.Thread] = None
        self.is_recording = False
        self.groq_key = os.getenv("GROQ_API_KEY", "")

        self._devices: list[tuple[int, str]] = list_input_devices()
        self._device_labels = ["Par défaut (système)"] + [f"{idx}: {name}" for idx, name in self._devices]

        self._build_ui()
        self._refresh_stats()
        self._poll_job = self.after(100, self.poll_queue_loop)

        if not self.groq_key:
            self.after(300, self._show_onboarding)

    # ---------- UI ----------
    def _build_ui(self) -> None:
        banner = ctk.CTkFrame(self, height=50, fg_color="#1a1c1e")
        banner.pack(fill="x")
        ctk.CTkLabel(
            banner, text="OMICRON OS PRO", font=("Segoe UI", 14, "bold"), text_color="#3b8ed0"
        ).pack(side="left", padx=20, pady=10)
        self.stats_label = ctk.CTkLabel(banner, text="", font=("Segoe UI", 11), text_color="#95a5a6")
        self.stats_label.pack(side="right", padx=20)

        self.tabview = ctk.CTkTabview(self)
        self.tabview.pack(padx=20, pady=15, expand=True, fill="both")
        tab_live = self.tabview.add("Capture Temps Réel")
        tab_search = self.tabview.add("Recherche")
        tab_config = self.tabview.add("Paramètres")

        # -- Onglet capture --
        top_row = ctk.CTkFrame(tab_live, fg_color="transparent")
        top_row.pack(fill="x", padx=20, pady=(15, 5))
        self.btn_toggle = ctk.CTkButton(
            top_row,
            text="▶ ACTIVER L'ÉCOUTE (VAD adaptatif)",
            font=("Segoe UI", 13, "bold"),
            command=self.toggle_recording,
            fg_color="#2ecc71",
            hover_color="#27ae60",
            height=45,
        )
        self.btn_toggle.pack(side="left", expand=True, fill="x", padx=(0, 10))
        self.btn_diagnostic = ctk.CTkButton(
            top_row,
            text="🧪 TEST DIRECT (4s, sans VAD)",
            font=("Segoe UI", 12, "bold"),
            command=self.run_diagnostic,
            fg_color="#9b59b6",
            hover_color="#8e44ad",
            height=45,
            width=220,
        )
        self.btn_diagnostic.pack(side="right")

        # -- Diagnostic temps réel : niveau audio + compteurs VAD --
        diag_frame = ctk.CTkFrame(tab_live)
        diag_frame.pack(fill="x", padx=20, pady=(0, 10))
        ctk.CTkLabel(diag_frame, text="Niveau micro :", font=("Segoe UI", 11)).pack(side="left", padx=(15, 5), pady=10)
        self.level_bar = ctk.CTkProgressBar(diag_frame, width=200)
        self.level_bar.set(0.0)
        self.level_bar.pack(side="left", padx=5, pady=10)
        self.level_label = ctk.CTkLabel(diag_frame, text="-90 dBFS", font=("Consolas", 11), width=90)
        self.level_label.pack(side="left", padx=(5, 20), pady=10)
        self.vad_counter_label = ctk.CTkLabel(
            diag_frame, text="Trames analysées : 0  |  Voix détectée : 0", font=("Consolas", 11)
        )
        self.vad_counter_label.pack(side="left", padx=5, pady=10)

        split = ctk.CTkFrame(tab_live, fg_color="transparent")
        split.pack(expand=True, fill="both", padx=10, pady=5)

        col_trans = ctk.CTkFrame(split)
        col_trans.pack(side="left", expand=True, fill="both", padx=10, pady=5)
        ctk.CTkLabel(col_trans, text="Flux vocal filtré (Whisper)", font=("Segoe UI", 12, "bold")).pack(pady=5)
        self.txt_trans = ctk.CTkTextbox(col_trans, wrap="word", font=("Consolas", 11), state="disabled")
        self.txt_trans.pack(expand=True, fill="both", padx=10, pady=10)

        col_mem = ctk.CTkFrame(split)
        col_mem.pack(side="right", expand=True, fill="both", padx=10, pady=5)
        ctk.CTkLabel(col_mem, text="Mémoire filtrée (Qdrant)", font=("Segoe UI", 12, "bold")).pack(pady=5)
        self.txt_mem = ctk.CTkTextbox(
            col_mem, wrap="word", font=("Segoe UI", 11), text_color="#a5b1c2", state="disabled"
        )
        self.txt_mem.pack(expand=True, fill="both", padx=10, pady=10)

        # -- Onglet recherche --
        ctk.CTkLabel(
            tab_search,
            text="Interrogez la base avec une phrase libre :",
            font=("Segoe UI", 12, "italic"),
            text_color="#95a5a6",
        ).pack(pady=(15, 5), padx=20, anchor="w")
        search_row = ctk.CTkFrame(tab_search, fg_color="transparent")
        search_row.pack(fill="x", padx=20, pady=10)
        self.entry_search = ctk.CTkEntry(
            search_row, height=40, font=("Segoe UI", 12),
            placeholder_text="Ex: qu'est-ce que j'ai dit sur le projet X ?",
        )
        self.entry_search.pack(side="left", expand=True, fill="x")
        self.entry_search.bind("<Return>", self.perform_search)

        ctk.CTkLabel(search_row, text="  Top", font=("Segoe UI", 11)).pack(side="left", padx=(10, 2))
        self.entry_k = ctk.CTkEntry(search_row, width=50, height=40)
        self.entry_k.insert(0, "8")
        self.entry_k.pack(side="left")

        row = ctk.CTkFrame(tab_search, fg_color="transparent")
        row.pack(fill="x", padx=20)
        ctk.CTkButton(
            row, text="🔍 RECHERCHER", command=self.perform_search, fg_color="#3498db", hover_color="#2980b9"
        ).pack(side="left", pady=5)
        self.btn_ai_pack = ctk.CTkButton(
            row,
            text="🤖 PRÉPARER POUR IA EXTERNE (copie presse-papier)",
            command=self.prepare_ai_pack,
            fg_color="#9b59b6",
            hover_color="#8e44ad",
            state="disabled",
        )
        self.btn_ai_pack.pack(side="left", padx=10, pady=5)
        ctk.CTkButton(
            row, text="⬇ EXPORTER TOUTE LA MÉMOIRE (JSON)", command=self.export_memory, fg_color="#34495e"
        ).pack(side="right", pady=5)

        self.txt_results = ctk.CTkTextbox(tab_search, wrap="word", font=("Segoe UI", 12), state="disabled")
        self.txt_results.pack(expand=True, fill="both", padx=20, pady=15)

        self._last_results: list[dict[str, Any]] = []
        self._last_query = ""

        # -- Onglet configuration --
        ctk.CTkLabel(tab_config, text="Clé API Groq Cloud :", font=("Segoe UI", 12, "bold")).pack(
            pady=(30, 5), padx=30, anchor="w"
        )
        self.entry_key = ctk.CTkEntry(tab_config, show="*", width=500, height=35)
        self.entry_key.insert(0, self.groq_key)
        self.entry_key.pack(pady=5, padx=30, anchor="w")

        ctk.CTkLabel(tab_config, text="Périphérique d'entrée :", font=("Segoe UI", 12, "bold")).pack(
            pady=(20, 5), padx=30, anchor="w"
        )
        device_row = ctk.CTkFrame(tab_config, fg_color="transparent")
        device_row.pack(pady=5, padx=30, anchor="w", fill="x")
        self.device_combo = ctk.CTkComboBox(
            device_row, width=440, values=self._device_labels or ["Aucun périphérique détecté"]
        )
        self.device_combo.set(self._device_labels[0] if self._device_labels else "Aucun périphérique détecté")
        self.device_combo.pack(side="left")
        ctk.CTkButton(device_row, text="🔄", width=40, command=self.refresh_devices).pack(side="left", padx=10)

        ctk.CTkButton(tab_config, text="Sauvegarder", command=self.save_config, fg_color="#34495e").pack(
            pady=20, padx=30, anchor="w"
        )

    def _show_onboarding(self) -> None:
        win = ctk.CTkToplevel(self)
        win.title("Bienvenue")
        win.geometry("480x260")
        win.grab_set()
        ctk.CTkLabel(win, text="Bienvenue dans Omicron OS Pro", font=("Segoe UI", 15, "bold")).pack(pady=(20, 10))
        ctk.CTkLabel(
            win,
            wraplength=420,
            justify="left",
            text=(
                "Pour démarrer, renseigne ta clé API Groq Cloud (gratuite sur console.groq.com).\n"
                "Elle servira à transcrire ta voix (Whisper) et à trier les informations importantes (Llama 3.3)."
            ),
        ).pack(pady=5, padx=20)
        entry = ctk.CTkEntry(win, show="*", width=400, placeholder_text="gsk_...")
        entry.pack(pady=15)

        def save_and_close() -> None:
            self.groq_key = entry.get().strip()
            self.entry_key.delete(0, "end")
            self.entry_key.insert(0, self.groq_key)
            if self.groq_key:
                with open(".env", "w") as f:
                    f.write(f"GROQ_API_KEY={self.groq_key}\n")
            win.destroy()

        ctk.CTkButton(win, text="Démarrer", command=save_and_close).pack(pady=10)

    # ---------- Sélection du périphérique ----------
    def refresh_devices(self) -> None:
        self._devices = list_input_devices()
        self._device_labels = ["Par défaut (système)"] + [f"{idx}: {name}" for idx, name in self._devices]
        self.device_combo.configure(values=self._device_labels or ["Aucun périphérique détecté"])
        self.device_combo.set(self._device_labels[0] if self._device_labels else "Aucun périphérique détecté")

    def _selected_device_index(self) -> Optional[int]:
        label = self.device_combo.get()
        if not label or label.startswith("Par défaut") or ":" not in label:
            return None
        try:
            return int(label.split(":", 1)[0])
        except ValueError:
            return None

    # ---------- Actions ----------
    def toggle_recording(self) -> None:
        if not self.groq_key:
            self.log(self.txt_trans, "🚨 Clé API Groq manquante (onglet Paramètres).")
            return

        if not self.is_recording:
            self.stop_evt.clear()
            self.is_recording = True
            self.btn_toggle.configure(text="⏹ ARRÊTER", fg_color="#e74c3c", hover_color="#c0392b")
            # Réinitialisation visuelle immédiate du VU-mètre et des compteurs :
            # la nouvelle session démarre à 0, sans attendre le premier message.
            self._update_level_display(-90.0, 0, 0)
            device = self._selected_device_index()
            self.audio_thread = threading.Thread(
                target=audio_capture_thread,
                args=(self.stop_evt, self.audio_q, self.result_q, device),
                daemon=True,
            )
            self.pipeline_thread = threading.Thread(
                target=processing_pipeline_thread,
                args=(self.groq_key, self.stop_evt, self.audio_q, self.result_q, self.core, self.embed_model),
                daemon=True,
            )
            self.audio_thread.start()
            self.pipeline_thread.start()
            self.log(self.txt_trans, "🎤 Écoute active (fréquence native détectée automatiquement).")
        else:
            self._stop_background_threads()
            self.is_recording = False
            self.btn_toggle.configure(
                text="▶ ACTIVER L'ÉCOUTE (VAD adaptatif)", fg_color="#2ecc71", hover_color="#27ae60"
            )
            self.log(self.txt_trans, "🛑 Écoute suspendue.")

    def run_diagnostic(self) -> None:
        """Lance le test direct (sans VAD) dans un thread pour ne pas geler l'UI."""
        if not self.groq_key:
            self.log(self.txt_trans, "🚨 Clé API Groq manquante (onglet Paramètres).")
            return
        if self.is_recording:
            self.log(self.txt_trans, "⚠️ Arrête l'écoute continue avant de lancer le test direct.")
            return
        self.btn_diagnostic.configure(state="disabled", text="🧪 Test en cours…")
        device = self._selected_device_index()
        threading.Thread(
            target=self._run_diagnostic_and_reenable, args=(device,), daemon=True
        ).start()

    def _run_diagnostic_and_reenable(self, device: Optional[int]) -> None:
        quick_diagnostic_thread(self.groq_key, device, self.result_q)
        self.result_q.put({"type": "_diagnostic_done"})

    def _stop_background_threads(self, timeout: float = 2.0) -> None:
        """Signale l'arrêt et attend (avec délai borné) la fin propre des threads
        pour libérer le flux audio sans jamais geler l'interface."""
        self.stop_evt.set()
        for thread in (self.audio_thread, self.pipeline_thread):
            if thread is not None and thread.is_alive():
                thread.join(timeout=timeout)
        self.audio_thread = None
        self.pipeline_thread = None

    def perform_search(self, event: Any = None) -> None:
        query = self.entry_search.get().strip()
        if not query:
            return
        try:
            k = max(1, min(50, int(self.entry_k.get().strip())))
        except ValueError:
            k = 8

        self.txt_results.configure(state="normal")
        self.txt_results.delete("1.0", "end")
        self.txt_results.insert("end", f"🔎 Requête : '{query}' (top {k})\n⏳ Recherche...\n\n")
        self.txt_results.configure(state="disabled")
        self.update_idletasks()

        vec = self.embed_model.encode(query).tolist()
        results = self.core.search_semantic(vec, k=k)
        self._last_results = results
        self._last_query = query
        self.btn_ai_pack.configure(state="normal" if results else "disabled")

        self.txt_results.configure(state="normal")
        self.txt_results.delete("1.0", "end")
        if not results:
            self.txt_results.insert("end", "❌ Aucun souvenir pertinent trouvé.\n")
        else:
            for i, r in enumerate(results, 1):
                self.txt_results.insert(
                    "end",
                    f"[{i}] Similarité : {r['similarity'] * 100:.1f}%\n"
                    f"    📍 {r['category'].upper()}\n"
                    f"    🧠 {r['content']}\n"
                    f"    🏷️ {', '.join(r['keywords'])}\n"
                    f"    🕒 {r['timestamp']}\n\n",
                )
        self.txt_results.configure(state="disabled")

    def prepare_ai_pack(self) -> None:
        if not self._last_results:
            return

        lines = [
            "Voici une série de souvenirs personnels extraits de ma mémoire augmentée "
            "(captés via transcription vocale puis filtrés pour ne garder que les "
            f"éléments importants, en lien avec la requête : « {self._last_query} »).",
            "Utilise ces éléments comme matière première fiable sur ma vie/mes pensées. "
            "Réponds à ma demande en t'appuyant uniquement sur ces faits, sans inventer "
            "de détails qui n'y figurent pas.",
            "",
            "=== SOUVENIRS (du plus pertinent au moins pertinent) ===",
        ]
        for i, r in enumerate(self._last_results, 1):
            lines.append(
                f"\n[{i}] ({r['category']}, {r['timestamp'][:10]}) {r['content']}"
                + (f" — mots-clés: {', '.join(r['keywords'])}" if r["keywords"] else "")
            )
        lines.append(
            "\n=== FIN DES SOUVENIRS ===\n"
            "Ma demande : [écris ici ce que tu veux que l'IA fasse avec ces souvenirs]"
        )
        pack = "\n".join(lines)

        self.clipboard_clear()
        self.clipboard_append(pack)
        self.update()

        self.txt_results.configure(state="normal")
        self.txt_results.insert(
            "end",
            f"\n📋 {len(self._last_results)} souvenirs copiés dans le presse-papier, "
            f"prêts à coller dans ChatGPT/Claude.\n",
        )
        self.txt_results.configure(state="disabled")

    def export_memory(self) -> None:
        path = filedialog.asksaveasfilename(
            defaultextension=".json", filetypes=[("JSON", "*.json")], initialfile="omicron_export.json"
        )
        if not path:
            return
        try:
            n = self.core.export_all(path)
            self.log(self.txt_trans, f"⬇ {n} souvenirs exportés vers {path}")
        except Exception as exc:
            self.log(self.txt_trans, f"🚨 Échec de l'export : {exc}")

    def save_config(self) -> None:
        self.groq_key = self.entry_key.get().strip()
        with open(".env", "w") as f:
            f.write(f"GROQ_API_KEY={self.groq_key}\n")
        self.log(self.txt_trans, "✅ Configuration sauvegardée.")

    # ---------- Helpers ----------
    def log(self, box: ctk.CTkTextbox, text: str) -> None:
        box.configure(state="normal")
        box.insert("end", text + "\n\n")
        box.yview("end")
        box.configure(state="disabled")

    def _refresh_stats(self) -> None:
        self.stats_label.configure(text=f"{self.core.count()} souvenirs en mémoire")
        self._stats_job = self.after(5000, self._refresh_stats)

    def _update_level_display(self, dbfs: float, frames_total: int, frames_voice: int) -> None:
        # Défense en profondeur côté UI : même si l'audio est déjà assaini en
        # amont, on ne laisse jamais une valeur non finie atteindre le widget.
        if not np.isfinite(dbfs):
            dbfs = -90.0
        normalized = max(0.0, min(1.0, (dbfs + 60.0) / 60.0))
        self.level_bar.set(normalized)
        self.level_label.configure(text=f"{dbfs:5.1f} dBFS")
        self.vad_counter_label.configure(
            text=f"Trames analysées : {frames_total}  |  Voix détectée : {frames_voice}"
        )

    def poll_queue_loop(self) -> None:
        while not self.result_q.empty():
            try:
                res = self.result_q.get_nowait()
            except queue.Empty:
                break
            msg_type = res.get("type")
            if msg_type == "transcript":
                self.log(self.txt_trans, res["text"])
            elif msg_type == "memory":
                self.log(self.txt_mem, f"✨ {res['text']}")
            elif msg_type == "error":
                self.log(self.txt_trans, f"🚨 {res['msg']}")
            elif msg_type == "warning":
                self.log(self.txt_trans, f"⚠️ {res['msg']}")
            elif msg_type == "info":
                self.log(self.txt_trans, f"ℹ️ {res['msg']}")
            elif msg_type == "vad_log":
                self.log(self.txt_trans, res["text"])
            elif msg_type == "level":
                self._update_level_display(res["dbfs"], res["frames_total"], res["frames_voice"])
            elif msg_type == "_diagnostic_done":
                self.btn_diagnostic.configure(state="normal", text="🧪 TEST DIRECT (4s, sans VAD)")
        self._poll_job = self.after(100, self.poll_queue_loop)

    def on_closing(self) -> None:
        """Arrête proprement les threads en arrière-plan et libère le flux audio
        avant de fermer la fenêtre, pour éviter tout gel ou processus fantôme."""
        try:
            if self._poll_job is not None:
                self.after_cancel(self._poll_job)
            if getattr(self, "_stats_job", None) is not None:
                self.after_cancel(self._stats_job)
        except Exception:
            pass
        self._stop_background_threads(timeout=2.0)
        self.destroy()


if __name__ == "__main__":
    app = OmicronProApp()
    app.mainloop()