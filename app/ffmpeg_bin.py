"""Locate the ffmpeg executable once, from the most specific source to the least.

Order: ``CLIPFORGE_FFMPEG`` env var -> ``<project>/ffmpeg/`` (what the Windows
installer creates) -> ``PATH`` -> the static binary bundled with the optional
``imageio-ffmpeg`` package. If nothing is found we return the bare name
``"ffmpeg"`` so callers keep their existing ``FileNotFoundError`` handling and
show the same friendly "install ffmpeg" message.
"""

from __future__ import annotations

import os
import shutil
import sys
from functools import lru_cache
from pathlib import Path

from .paths import ROOT_DIR

_EXE = "ffmpeg.exe" if sys.platform.startswith("win") else "ffmpeg"


@lru_cache(maxsize=1)
def ffmpeg_exe() -> str:
    override = os.environ.get("CLIPFORGE_FFMPEG", "").strip()
    if override and Path(override).is_file():
        return override

    local = ROOT_DIR / "ffmpeg" / _EXE
    if local.is_file():
        return str(local)

    on_path = shutil.which("ffmpeg")
    if on_path:
        return on_path

    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:  # noqa: BLE001 - optional dependency, any failure means "not available"
        return "ffmpeg"


def ffmpeg_available() -> bool:
    exe = ffmpeg_exe()
    return Path(exe).is_file() or shutil.which(exe) is not None
