"""Central filesystem layout for the project.

All other modules import these so directory locations are defined exactly once.
The directories are created on import (and again at startup) so the very first
run works without any manual setup.
"""

from __future__ import annotations

import os
from pathlib import Path

# Project root = the directory that contains the `app/` package.
ROOT_DIR = Path(__file__).resolve().parent.parent

DOWNLOADS_DIR = ROOT_DIR / "downloads"
TRANSCRIPTS_DIR = ROOT_DIR / "transcripts"
CLIPS_DIR = ROOT_DIR / "clips"
ASSETS_DIR = ROOT_DIR / "assets"
FONTS_DIR = ASSETS_DIR / "fonts"
MASKS_DIR = ASSETS_DIR / "masks"
# Background-music library. Users can drop .mp3/.m4a/.wav files straight in here,
# or upload them through the UI — both show up as track options.
MUSIC_DIR = ASSETS_DIR / "music"
STATIC_DIR = ROOT_DIR / "static"
# Built React dashboard (web/dist) — served as the primary frontend when present.
WEB_DIST_DIR = ROOT_DIR / "web" / "dist"
# Local-only app configuration: TikTok developer app credentials and the connected
# account's tokens. Never served over HTTP, never bundled or committed (see .gitignore).
CONFIG_DIR = ROOT_DIR / "config"
TIKTOK_APP_FILE = CONFIG_DIR / "tiktok_app.json"
TIKTOK_ACCOUNT_FILE = CONFIG_DIR / "tiktok_account.json"
# Optional AI video generator: its Python packages (torch, diffusers, ...) are installed on
# demand, and the model weights (~34 GB) are cached, in ONE short folder under the user's home
# (override: CLIPFORGE_GEN_HOME). Short because torch's tree is deep and Windows paths top out
# at 260 characters; outside the app folder so reinstalling or updating ClipForge keeps the
# multi-GB download.
GEN_DIR = Path(os.environ.get("CLIPFORGE_GEN_HOME") or (Path.home() / ".clipforge-gen"))
GEN_LIBS_DIR = GEN_DIR / "libs"
GEN_HF_HOME = GEN_DIR / "hf"


def ensure_dirs() -> None:
    """Create every runtime directory if it does not already exist."""
    for directory in (
        DOWNLOADS_DIR,
        TRANSCRIPTS_DIR,
        CLIPS_DIR,
        ASSETS_DIR,
        FONTS_DIR,
        MASKS_DIR,
        MUSIC_DIR,
        STATIC_DIR,
        CONFIG_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)


# Create directories eagerly so importing any module is enough to get a working
# tree. Startup also calls ensure_dirs() defensively.
ensure_dirs()
