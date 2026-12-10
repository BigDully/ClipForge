"""Keep only the streamer's voice in a live transcript.

Whisper transcribes everything it hears: the streamer, but also game dialogue,
cutscenes, videos they react to. For a stream clip only the streamer's words
belong in the captions (and in choosing the moment).

How: every short stretch of speech gets a *voice embedding* from a small local
speaker model (WeSpeaker ResNet34, ONNX, ~26 MB, downloaded once). The streamer
is the voice that keeps coming back: within a session we find the biggest group
of mutually similar stretches and keep its average as the streamer's voice
profile, refined chunk after chunk. Words from stretches that do not match the
profile are dropped.

Everything runs on the CPU with onnxruntime (already installed with
faster-whisper). Any failure leaves the transcript untouched.
"""

from __future__ import annotations

import logging
import subprocess
import sys
import threading
from pathlib import Path
from typing import Dict, List, Optional

from .ffmpeg_bin import ffmpeg_exe
from .paths import ASSETS_DIR

logger = logging.getLogger(__name__)

MODEL_REPO = "Wespeaker/wespeaker-voxceleb-resnet34-LM"
MODEL_FILE = "voxceleb_resnet34_LM.onnx"
MODEL_PATH = ASSETS_DIR / "models" / MODEL_FILE
SR = 16000
MIN_SPAN = 1.0          # seconds of speech needed for a reliable embedding
MAX_SPAN = 6.0
SAME_VOICE = 0.55       # cosine similarity that counts as "the same person"
KEEP = 0.42             # below this vs the profile, a stretch is not the streamer
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform.startswith("win") else 0

_session = None
_session_lock = threading.Lock()


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
def _model():
    global _session
    with _session_lock:
        if _session is None:
            import onnxruntime as ort

            if not MODEL_PATH.is_file():
                from huggingface_hub import hf_hub_download

                MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
                got = hf_hub_download(MODEL_REPO, MODEL_FILE, local_dir=str(MODEL_PATH.parent))
                if Path(got) != MODEL_PATH and Path(got).is_file():
                    Path(got).replace(MODEL_PATH)
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 4
            _session = ort.InferenceSession(str(MODEL_PATH), opts, providers=["CPUExecutionProvider"])
        return _session


def _fbank(wave):
    """Kaldi-style 80-bin log-mel filterbank (what WeSpeaker was trained on), mean-normalised."""
    import numpy as np

    x = wave.astype(np.float64) * 32768.0
    frame, shift, nfft = 400, 160, 512
    if len(x) < frame:
        return None
    n = 1 + (len(x) - frame) // shift
    idx = np.arange(frame)[None, :] + shift * np.arange(n)[:, None]
    frames = x[idx]
    frames = frames - frames.mean(axis=1, keepdims=True)
    frames = np.concatenate([frames[:, :1], frames[:, 1:] - 0.97 * frames[:, :-1]], axis=1)
    win = (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(frame) / (frame - 1))) ** 0.85  # povey
    spec = np.abs(np.fft.rfft(frames * win, n=nfft)) ** 2

    def mel(f):
        return 1127.0 * np.log(1.0 + f / 700.0)

    lo, hi = mel(20.0), mel(SR / 2)
    centers = np.linspace(lo, hi, 82)
    bins = mel(np.arange(nfft // 2 + 1) * SR / nfft)
    fb = np.zeros((80, nfft // 2 + 1))
    for m in range(80):
        left, c, right = centers[m], centers[m + 1], centers[m + 2]
        up = (bins - left) / (c - left)
        down = (right - bins) / (right - c)
        fb[m] = np.maximum(0.0, np.minimum(up, down))
    feats = np.log(np.maximum(spec @ fb.T, np.finfo(float).eps))
    feats -= feats.mean(axis=0, keepdims=True)
    return feats.astype(np.float32)


def _embed(wave) -> Optional["object"]:
    import numpy as np

    feats = _fbank(wave)
    if feats is None or len(feats) < 50:
        return None
    sess = _model()
    out = sess.run(None, {sess.get_inputs()[0].name: feats[None, :, :]})[0][0]
    norm = float(np.linalg.norm(out))
    return out / norm if norm > 0 else None


def _load_audio(path: Path):
    import numpy as np

    proc = subprocess.run(
        [ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-i", str(path), "-vn", "-ac", "1",
         "-ar", str(SR), "-f", "s16le", "pipe:1"],
        capture_output=True, stdin=subprocess.DEVNULL, creationflags=_NO_WINDOW,
    )
    return np.frombuffer(proc.stdout or b"", dtype=np.int16).astype(np.float32) / 32768.0


# --------------------------------------------------------------------------- #
# Speech stretches
# --------------------------------------------------------------------------- #
def _stretches(words: List[dict]) -> List[List[int]]:
    """Group word indices into stretches split at pauses (one voice per stretch, mostly)."""
    groups: List[List[int]] = []
    cur: List[int] = []
    for i, w in enumerate(words):
        if cur:
            prev = words[cur[-1]]
            too_long = float(w["end"]) - float(words[cur[0]]["start"]) > MAX_SPAN
            if float(w["start"]) - float(prev["end"]) > 0.45 or too_long:
                groups.append(cur)
                cur = []
        cur.append(i)
    if cur:
        groups.append(cur)
    return groups


# --------------------------------------------------------------------------- #
# Session profiles
# --------------------------------------------------------------------------- #
class VoiceProfile:
    """The streamer's voice for one live session.

    Keeps the stretches heard so far (the most recent ``POOL`` of them) and takes
    the biggest group of mutually similar ones, weighted by duration, as the
    streamer: over a live, the streamer talks far more than any single game
    character, so this group is theirs even when cutscenes bring many voices.
    """

    POOL = 400

    def __init__(self) -> None:
        self.centroid = None
        self.pool: list = []

    def update(self, embs: list, durs: List[float]) -> None:
        import numpy as np

        self.pool = (self.pool + list(zip(embs, durs)))[-self.POOL:]
        vecs = np.stack([e for e, _ in self.pool])
        ds = np.array([d for _, d in self.pool])
        sims = vecs @ vecs.T
        support = ((sims >= SAME_VOICE) * ds[None, :]).sum(axis=1)
        members = sims[int(np.argmax(support))] >= SAME_VOICE
        c = (vecs[members] * ds[members, None]).sum(axis=0)
        self.centroid = c / np.linalg.norm(c)


_PROFILES: Dict[str, VoiceProfile] = {}
_PROFILES_LOCK = threading.Lock()


def profile(key: str) -> VoiceProfile:
    with _PROFILES_LOCK:
        return _PROFILES.setdefault(key, VoiceProfile())


def drop_profile(key: str) -> None:
    with _PROFILES_LOCK:
        _PROFILES.pop(key, None)


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #
def keep_main_voice(source: Path, transcript: dict, profile_key: str) -> dict:
    """A copy of ``transcript`` with only the streamer's words (and matching segments).

    Stretches too brief to identify alone are judged on the audio around them.
    Returns the transcript unchanged
    if anything goes wrong or no speech can be analysed.
    """
    import numpy as np

    words = transcript.get("words") or []
    if not words:
        return transcript
    try:
        audio = _load_audio(source)
        groups = _stretches(words)
        embs, durs, which = [], [], []
        for gi, g in enumerate(groups):
            a, b = float(words[g[0]]["start"]), float(words[g[-1]]["end"])
            if b - a < MIN_SPAN:
                continue
            e = _embed(audio[int(a * SR): int(b * SR)])
            if e is not None:
                embs.append(e)
                durs.append(b - a)
                which.append(gi)
        if not embs:
            return transcript
        prof = profile(profile_key)
        prof.update(embs, durs)
        if prof.centroid is None:
            return transcript
        verdict: List[Optional[bool]] = [None] * len(groups)
        for gi, e in zip(which, embs):
            verdict[gi] = float(e @ prof.centroid) >= KEEP
        # Brief stretches ("What?!", "Bro."): too short to identify alone, so listen
        # to 1.6 s around them. Clear matches / clear mismatches decide; anything in
        # between follows the nearest identified neighbour.
        short = [gi for gi in range(len(groups)) if verdict[gi] is None]
        unsure = []
        for gi in short:
            g = groups[gi]
            mid = (float(words[g[0]]["start"]) + float(words[g[-1]]["end"])) / 2
            e = _embed(audio[max(0, int((mid - 0.8) * SR)): int((mid + 0.8) * SR)])
            sim = float(e @ prof.centroid) if e is not None else None
            if sim is not None and sim >= KEEP:
                verdict[gi] = True
            elif sim is not None and sim < 0.25:
                verdict[gi] = False
            else:
                unsure.append(gi)
        for gi in unsure:
            left = next((verdict[k] for k in range(gi - 1, -1, -1) if verdict[k] is not None), None)
            right = next((verdict[k] for k in range(gi + 1, len(groups)) if verdict[k] is not None), None)
            verdict[gi] = bool(left) or bool(right)
        keep_idx = {i for gi, g in enumerate(groups) if verdict[gi] for i in g}
        kept = [w for i, w in enumerate(words) if i in keep_idx]
        dropped = len(words) - len(kept)
        logger.info("Voice filter: kept %d of %d words (%d dropped as other voices / game).", len(kept), len(words), dropped)
        segs = []
        for s in transcript.get("segments") or []:
            sw = [w for w in kept if float(w["start"]) >= float(s["start"]) - 0.05 and float(w["end"]) <= float(s["end"]) + 0.05]
            if sw:
                segs.append({**s, "start": float(sw[0]["start"]), "end": float(sw[-1]["end"]),
                             "text": " ".join(str(w["word"]).strip() for w in sw)})
        return {**transcript, "words": kept, "segments": segs, "voice_filtered": dropped}
    except Exception:  # noqa: BLE001 - captions with the game's lines beat no clip at all
        logger.warning("Voice filter failed; keeping every word.", exc_info=True)
        return transcript
