"""Video encoder choice: NVIDIA NVENC when it demonstrably works, else libx264.

NVENC is picked automatically (``CLIPFORGE_ENCODER=auto``, the default) only if a
tiny test encode succeeds, and is switched off for the rest of the session the
first time a real render fails with it, so an unusual GPU/driver can never break
rendering - the clip is simply re-rendered on the CPU.

Settings were measured against a near-lossless reference (SSIM/PSNR) so the two
encoders give the same visual quality: NVENC ``p4`` + ``-cq 26`` (+ adaptive
quantisation) matches x264 ``fast`` / CRF 18 at about half the encode time.
Override with ``CLIPFORGE_ENCODER=cpu|nvenc``, ``CLIPFORGE_CRF`` (x264 quality,
0-51), ``CLIPFORGE_PRESET`` (x264 speed) and ``CLIPFORGE_NVENC_CQ``.
"""

from __future__ import annotations

import logging
import os
import subprocess
import sys
import threading
from functools import lru_cache

from .ffmpeg_bin import ffmpeg_exe

logger = logging.getLogger(__name__)

_X264_PRESETS = {"ultrafast", "superfast", "veryfast", "faster", "fast", "medium", "slow", "slower"}
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform.startswith("win") else 0

_lock = threading.Lock()
_hardware_disabled = False


def mode() -> str:
    value = os.environ.get("CLIPFORGE_ENCODER", "auto").strip().lower()
    return value if value in {"auto", "cpu", "nvenc"} else "auto"


def _crf() -> int:
    raw = os.environ.get("CLIPFORGE_CRF", "18")
    return int(raw) if raw.isdigit() and 0 <= int(raw) <= 51 else 18


@lru_cache(maxsize=1)
def nvenc_works() -> bool:
    """True if this ffmpeg can actually encode with h264_nvenc on this machine."""
    try:
        proc = subprocess.run(
            [
                ffmpeg_exe(), "-hide_banner", "-loglevel", "error",
                "-f", "lavfi", "-i", "color=c=black:s=256x256:r=25:d=0.4",
                "-frames:v", "5", "-c:v", "h264_nvenc", "-f", "null", "-",
            ],
            capture_output=True, timeout=30, creationflags=_NO_WINDOW,
        )
        return proc.returncode == 0
    except Exception:  # noqa: BLE001 - missing ffmpeg, timeout, anything: no NVENC
        return False


def use_hardware() -> bool:
    """Should the next render try NVENC first?"""
    with _lock:
        if _hardware_disabled:
            return False
    chosen = mode()
    if chosen == "cpu":
        return False
    return True if chosen == "nvenc" else nvenc_works()


def disable_hardware(reason: str) -> None:
    """Stop using NVENC for the rest of this session (a real render failed)."""
    global _hardware_disabled
    with _lock:
        already = _hardware_disabled
        _hardware_disabled = True
    if not already:
        logger.warning("Hardware encoding disabled for this session, using the CPU: %s", reason)


def video_args(hardware: bool) -> list[str]:
    if hardware:
        raw = os.environ.get("CLIPFORGE_NVENC_CQ", "")
        cq = raw if raw.isdigit() and 0 <= int(raw) <= 51 else str(min(51, _crf() + 8))
        return [
            "-c:v", "h264_nvenc", "-preset", "p4", "-tune", "hq", "-rc", "vbr", "-cq", cq,
            "-b:v", "0", "-spatial-aq", "1", "-temporal-aq", "1", "-pix_fmt", "yuv420p",
        ]
    preset = os.environ.get("CLIPFORGE_PRESET", "fast")
    if preset not in _X264_PRESETS:
        preset = "fast"
    return ["-c:v", "libx264", "-preset", preset, "-crf", str(_crf()), "-pix_fmt", "yuv420p"]
