"""Local AI video generator: engine description, optional install, and environment.

The generator is a text-to-video model that runs entirely on this machine (no
cloud service, so no third-party content filter and nothing leaves the PC). It is
an *optional* add-on: torch + diffusers are about 5 GB, so they are installed on
demand (``start_install``) into ``config/videogen/libs`` instead of bloating the
base app, and the model weights (about 34 GB) are downloaded the first time a video
is generated. The model itself runs in a separate worker process
(``videogen_worker.py``) so a crash or an out-of-memory error can never take the
server down, and the GPU memory is fully released between videos.

ClipForge adds no prompt filter of its own on top of the model.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

from .paths import GEN_DIR, GEN_HF_HOME, GEN_LIBS_DIR

logger = logging.getLogger("ai_video_clipper.videogen")

_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform.startswith("win") else 0
WORKER_FILE = Path(__file__).with_name("videogen_worker.py")
MARKER_FILE = GEN_DIR / "installed.json"
PIP_PYZ = GEN_DIR / "pip.pyz"
PIP_PYZ_URL = "https://bootstrap.pypa.io/pip/pip.pyz"
TORCH_INDEX = "https://download.pytorch.org/whl/cu128"  # CUDA 12.8: needed by RTX 50-series (Blackwell)

# Pip is run with --target so nothing touches the Python install itself. Order matters:
# torch comes from the CUDA index ONLY (PyPI's Windows torch is CPU-only and wins on version
# number if both indexes are visible), and nothing installed afterwards may depend on torch
# or pip would replace it with that CPU build (hence --no-deps for torchaudio / accelerate).
TORCH_PACKAGES = ["torch", "torchvision"]
# transformers is pinned to what the LTX pipelines support (>=5.8,<5.15).
LIB_PACKAGES = [
    "diffusers>=0.35", "transformers==5.14.1", "sentencepiece", "ftfy", "protobuf", "psutil",
    "einops", "colour-science", "av", "scipy", "tqdm", "cloudpickle", "pillow", "openimageio",
]
NO_DEPS_PACKAGES = ["accelerate"]  # its only torch-related requirement is already satisfied
# The LTX pipelines are published on GitHub only (not PyPI). They are pure Python and their build
# backend cannot run inside the embeddable Python's isolated build, so the two source packages
# are copied straight from the tagged release archive (pinned: the project moves fast).
LTX_SOURCE_URL = "https://github.com/Lightricks/LTX-2/archive/refs/tags/v1.4.2.zip"
LTX_PACKAGES = ("ltx-core", "ltx-pipelines")
INSTALL_VERSION = 3  # bump when the set of installed packages changes (forces the update card)


@dataclass(frozen=True)
class Quality:
    id: str
    label: str
    width: int
    height: int
    steps: int  # denoising steps per scene (progress bar)
    note: str
    # LTX generates long scenes in overlapping windows of this many frames (8k+1) that share
    # ``carry`` frames. Smaller windows need much less GPU memory at high resolution.
    window: int = 97
    carry: int = 25


@dataclass(frozen=True)
class Engine:
    id: str
    kind: str  # "ltx" | "wan"
    label: str
    size_gb: float
    fps: int
    max_seconds: float
    frame_grid: int  # frame counts must be grid*k + 1
    qualities: Dict[str, Quality]
    description: str
    has_audio: bool = False
    # The first scene can start from a given picture (used to continue a series episode
    # from the last frame of the previous one).
    start_image: bool = False
    guidance: float = 1.0
    # (repo, file or None for a repo snapshot) the engine needs, for download progress / readiness
    repos: tuple = ()


ENGINES: Dict[str, Engine] = {
    "ltx23": Engine(
        id="ltx23",
        kind="ltx",
        label="LTX-2.3 (22B)",
        size_gb=96.3,
        fps=24,
        max_seconds=10.0,
        frame_grid=8,
        has_audio=True,
        start_image=True,
        description=(
            "Lightricks' 22-billion-parameter video model: native 1080p, scenes up to 10 s, "
            "synchronized sound. Much sharper and more coherent than the 5B model."
        ),
        repos=("Lightricks/LTX-2.3", "Lightricks/LTX-2"),
        qualities={
            "draft": Quality("draft", "Draft", 512, 960, 11, "Quick test of a prompt (512x960)"),
            # 49-frame windows: at 1080p, 97-frame windows overflow the 32 GB card into system memory
            # (the refinement pass then takes 10 minutes per step instead of 8 seconds).
            "standard": Quality("standard", "Standard 1080p", 1088, 1920, 11, "Native 1080p vertical", window=49, carry=17),
        },
    ),
    "wan22-5b": Engine(
        id="wan22-5b",
        kind="wan",
        label="Wan 2.2 (5B, legacy)",
        size_gb=34.2,
        fps=24,
        max_seconds=5.0,
        frame_grid=4,
        guidance=5.0,
        description="Smaller, older model: 720p, 5 s per scene, no sound. Kept as a lighter fallback.",
        repos=("Wan-AI/Wan2.2-TI2V-5B-Diffusers",),
        qualities={
            "draft": Quality("draft", "Draft", 480, 832, 20, "Fast preview to test a prompt"),
            "standard": Quality("standard", "Standard", 704, 1280, 30, "Vertical 720p, good balance"),
            "high": Quality("high", "High", 704, 1280, 50, "Vertical 720p, best detail, slowest"),
        },
    ),
}
DEFAULT_ENGINE = "ltx23"

# A pure image-quality negative prompt. It steers away from visual artefacts; it does not
# restrict subject matter, and it is editable in the UI.
DEFAULT_NEGATIVE_PROMPT = (
    "blurry, low quality, jpeg artifacts, deformed, distorted, extra limbs, bad anatomy, "
    "watermark, logo, subtitles, static frame, overexposed"
)


def get_engine(engine_id: Optional[str]) -> Engine:
    return ENGINES.get(engine_id or DEFAULT_ENGINE) or ENGINES[DEFAULT_ENGINE]


def frames_for(seconds: float, fps: int, grid: int = 4) -> int:
    """Frame count for a duration: the next ``grid * k + 1`` at or above it (Wan 4k+1, LTX 8k+1),
    so a 5 s scene really is 5 s."""
    n = max(grid + 1, round(seconds * fps))
    return ((n - 1 + grid - 1) // grid) * grid + 1


def gen_python() -> str:
    """The interpreter the worker runs under (override: ``CLIPFORGE_GEN_PYTHON``)."""
    return os.environ.get("CLIPFORGE_GEN_PYTHON") or sys.executable


def worker_env(extra: Optional[dict] = None) -> dict:
    from .ffmpeg_bin import ffmpeg_exe

    env = dict(os.environ)
    ffdir = str(Path(ffmpeg_exe()).parent)
    env["PATH"] = os.pathsep.join([ffdir, env.get("PATH", "")])
    env["CLIPFORGE_GEN_LIBS"] = str(GEN_LIBS_DIR)
    env["HF_HOME"] = str(GEN_HF_HOME)
    env["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
    env["HF_HUB_DISABLE_TELEMETRY"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["TOKENIZERS_PARALLELISM"] = "false"
    if not sys.platform.startswith("win"):  # unsupported (and noisy) on Windows
        env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    if extra:
        env.update(extra)
    return env


# ---------------------------------------------------------------- environment state


def read_marker() -> Optional[dict]:
    try:
        data = json.loads(MARKER_FILE.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def ltx_sources_present() -> bool:
    return all((GEN_LIBS_DIR / d).is_dir() for d in ("ltx_core", "ltx_pipelines", "torchaudio"))


def is_installed() -> bool:
    """The generator's Python packages are all there (and current)."""
    marker = read_marker()
    return bool(
        marker and marker.get("ok") and marker.get("version", 0) >= INSTALL_VERSION
        and (GEN_LIBS_DIR / "torch").is_dir() and ltx_sources_present()
    )


def needs_update() -> bool:
    """An older install (e.g. only the first model's packages) exists and must be completed."""
    marker = read_marker()
    return bool(marker and marker.get("ok") and not is_installed())


def _dir_size(path: Path) -> int:
    """Bytes of real data under ``path``: symlinks count as nothing and hard links once, so
    the Hugging Face cache (blobs + snapshot links) is not double counted."""
    total = 0
    seen = set()
    try:
        for root, _dirs, files in os.walk(path):
            for name in files:
                try:
                    st = os.lstat(os.path.join(root, name))
                except OSError:
                    continue
                if os.path.islink(os.path.join(root, name)):
                    continue
                if st.st_nlink > 1:
                    key = (st.st_dev, st.st_ino)
                    if key in seen:
                        continue
                    seen.add(key)
                total += st.st_size
    except OSError:
        pass
    return total


LTX_CHECKPOINT = ("Lightricks/LTX-2.3", "ltx-2.3-22b-distilled-1.1.safetensors")
LTX_UPSAMPLER = ("Lightricks/LTX-2.3", "ltx-2.3-spatial-upscaler-x2-1.1.safetensors")
# The Gemma text encoder LTX-2.3 was trained with, taken from Lightricks' own ungated repo.
LTX_GEMMA_REPO = "Lightricks/LTX-2"
LTX_GEMMA_PATTERNS = [
    "text_encoder/config.json", "text_encoder/generation_config.json",
    "text_encoder/model.safetensors.index.json", "text_encoder/model-*.safetensors", "tokenizer/*",
]
LTX_GEMMA_LAST_SHARD = "text_encoder/model-00011-of-00011.safetensors"


def repo_cache_dir(repo: str) -> Path:
    return GEN_HF_HOME / "hub" / ("models--" + repo.replace("/", "--"))


def snapshot_dir(repo: str) -> Optional[Path]:
    """The newest downloaded snapshot of a repo, or None."""
    root = repo_cache_dir(repo)
    try:
        rev = (root / "refs" / "main").read_text(encoding="utf-8").strip()
        snap = root / "snapshots" / rev
        if snap.is_dir():
            return snap
        snaps = sorted((root / "snapshots").iterdir(), key=lambda p: p.stat().st_mtime)
        return snaps[-1] if snaps else None
    except OSError:
        return None


def _has_incomplete(repo: str) -> bool:
    return any((repo_cache_dir(repo) / "blobs").glob("*.incomplete"))


def model_downloaded_gb(engine: Engine) -> float:
    """How much of the model is on disk (including partial downloads), in GB.

    Whole cache folders are measured: with the xet downloader the bytes of an unfinished file
    are not in ``blobs/`` yet.
    """
    total = sum(_dir_size(repo_cache_dir(r)) for r in engine.repos) / 1e9
    return min(engine.size_gb, total)


# LTX two-stage generation needs width and height to be multiples of 64.

# Exact sizes of the two big LTX files: an interrupted download can never pass for a finished one.
LTX_EXPECTED_BYTES = {
    "ltx-2.3-22b-distilled-1.1.safetensors": 46_149_345_334,
    "ltx-2.3-spatial-upscaler-x2-1.1.safetensors": 995_743_560,
}


def _size(path: Path) -> int:
    try:
        return path.stat().st_size
    except OSError:
        return -1


def model_ready(engine: Engine) -> bool:
    """True once every weight file the engine needs was downloaded completely."""
    if engine.kind == "ltx":
        main = snapshot_dir(LTX_CHECKPOINT[0])
        gemma = snapshot_dir(LTX_GEMMA_REPO)
        return bool(
            main and all(_size(main / name) == size for name, size in LTX_EXPECTED_BYTES.items())
            and gemma and _size(gemma / LTX_GEMMA_LAST_SHARD) > 0 and (gemma / "tokenizer" / "tokenizer.json").exists()
            and not any((repo_cache_dir(LTX_GEMMA_REPO) / "blobs").glob("*.incomplete"))
        )
    if any(_has_incomplete(r) for r in engine.repos):
        return False
    snap = snapshot_dir(engine.repos[0])
    return bool(snap and all((snap / d).is_dir() for d in ("vae", "transformer", "text_encoder")))


def engine_info(engine: Engine) -> dict:
    return {
        "id": engine.id,
        "label": engine.label,
        "description": engine.description,
        "size_gb": engine.size_gb,
        "max_seconds": engine.max_seconds,
        "fps": engine.fps,
        "has_audio": engine.has_audio,
        "start_image": engine.start_image,
        "model_ready": model_ready(engine),
        "model_downloaded_gb": round(model_downloaded_gb(engine), 1),
        "qualities": [
            {"id": q.id, "label": q.label, "width": q.width, "height": q.height, "steps": q.steps, "note": q.note}
            for q in engine.qualities.values()
        ],
    }


def status() -> dict:
    marker = read_marker() or {}
    try:
        free_gb = round(shutil.disk_usage(GEN_DIR.anchor or str(GEN_DIR)).free / 1e9, 1)
    except OSError:
        free_gb = None
    default = get_engine(None)
    return {
        "installed": is_installed(),
        "needs_update": needs_update(),
        "install": install_snapshot(),
        "cuda": marker.get("cuda"),
        "gpu": marker.get("gpu"),
        "vram_gb": marker.get("vram_gb"),
        "torch": marker.get("torch"),
        "has_nvidia": bool(shutil.which("nvidia-smi")),
        "free_disk_gb": free_gb,
        "default_engine": default.id,
        "engines": [engine_info(e) for e in ENGINES.values()],
        "engine": engine_info(default),  # kept for older clients
        "default_negative_prompt": DEFAULT_NEGATIVE_PROMPT,
    }


# ---------------------------------------------------------------- one-time install


class _Install:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.state = "idle"  # idle | running | done | error
        self.step = 0
        self.steps = 5
        self.message = ""
        self.error = ""
        self.proc: Optional[subprocess.Popen] = None
        self.cancelled = False

    def set(self, **fields) -> None:
        with self.lock:
            for k, v in fields.items():
                setattr(self, k, v)


_INSTALL = _Install()


def install_snapshot() -> dict:
    s = _INSTALL
    with s.lock:
        return {"state": s.state, "step": s.step, "steps": s.steps, "message": s.message, "error": s.error}


def start_install() -> dict:
    s = _INSTALL
    with s.lock:
        if s.state == "running":
            return {"state": "running"}
        s.state, s.step, s.message, s.error, s.cancelled = "running", 0, "Starting...", "", False
    threading.Thread(target=_run_install, daemon=True, name="videogen-install").start()
    return {"state": "running"}


def cancel_install() -> None:
    s = _INSTALL
    s.cancelled = True
    proc = s.proc
    if proc and proc.poll() is None:
        try:
            proc.kill()
        except OSError:
            pass


def _pip_command() -> List[str]:
    """``python -m pip`` if pip exists, else the standalone ``pip.pyz`` (the bundled
    embeddable Python ships without pip)."""
    py = gen_python()
    try:
        ok = subprocess.run([py, "-m", "pip", "--version"], capture_output=True, timeout=60, creationflags=_NO_WINDOW).returncode == 0
    except Exception:  # noqa: BLE001
        ok = False
    if ok:
        return [py, "-m", "pip"]
    if not PIP_PYZ.exists():
        _INSTALL.set(message="Downloading pip...")
        GEN_DIR.mkdir(parents=True, exist_ok=True)
        tmp = PIP_PYZ.with_suffix(".part")
        with urllib.request.urlopen(PIP_PYZ_URL, timeout=60) as r, open(tmp, "wb") as f:
            shutil.copyfileobj(r, f)
        tmp.replace(PIP_PYZ)
    return [py, str(PIP_PYZ)]


_PIP_LINE = re.compile(r"^(Collecting|Downloading|Installing collected packages|Successfully installed)\s*(.*)$")


def _run_pip(args: List[str], label: str, *, no_deps: bool = False) -> None:
    s = _INSTALL
    cmd = _pip_command() + ["install", "--no-input", "--disable-pip-version-check", "--upgrade",
                            "--target", str(GEN_LIBS_DIR)] + (["--no-deps"] if no_deps else []) + args
    logger.info("videogen install: %s", " ".join(cmd))
    proc = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8",
        errors="replace", creationflags=_NO_WINDOW, env=worker_env(),
    )
    s.proc = proc
    tail: List[str] = []
    assert proc.stdout is not None
    for line in proc.stdout:
        line = line.strip()
        if not line:
            continue
        tail = (tail + [line])[-12:]
        m = _PIP_LINE.match(line)
        if m:
            s.set(message=f"{label}: {m.group(1).lower()} {m.group(2)}"[:140])
    code = proc.wait()
    s.proc = None
    if s.cancelled:
        raise RuntimeError("Installation cancelled.")
    if code != 0:
        raise RuntimeError(f"pip failed ({label}):\n" + "\n".join(tail[-6:]))


def probe() -> dict:
    """Ask the worker environment about torch/CUDA (run once, after install)."""
    proc = subprocess.run(
        [gen_python(), str(WORKER_FILE), "--probe"], capture_output=True, text=True, encoding="utf-8",
        errors="replace", timeout=300, creationflags=_NO_WINDOW, env=worker_env(),
    )
    for line in reversed((proc.stdout or "").splitlines()):
        if line.startswith("CFGEN "):
            data = json.loads(line[6:])
            if data.get("event") == "error":
                raise RuntimeError("The generator environment is broken: " + str(data.get("message")))
            return data
    raise RuntimeError("The generator environment did not start:\n" + ((proc.stderr or proc.stdout or "")[-600:]))


def _torch_base_version() -> Optional[str]:
    """``2.11.0`` from the installed ``torch-2.11.0+cu128.dist-info`` folder."""
    for d in GEN_LIBS_DIR.glob("torch-*.dist-info"):
        m = re.match(r"torch-([0-9][0-9.]*)", d.name)
        if m:
            return m.group(1).rstrip(".")
    return None


def _install_ltx_sources() -> None:
    """Copy ``ltx_core`` and ``ltx_pipelines`` out of the pinned GitHub release archive."""
    import io
    import zipfile

    data = urllib.request.urlopen(LTX_SOURCE_URL, timeout=180).read()
    archive = zipfile.ZipFile(io.BytesIO(data))
    for module in ("ltx_core", "ltx_pipelines"):
        shutil.rmtree(GEN_LIBS_DIR / module, ignore_errors=True)
    count = 0
    for name in archive.namelist():
        parts = name.split("/")
        # <archive root>/packages/<package>/src/<module>/...
        if (len(parts) > 5 and parts[1] == "packages" and parts[2] in LTX_PACKAGES and parts[3] == "src"
                and not name.endswith("/") and ".." not in parts):
            dest = GEN_LIBS_DIR.joinpath(*parts[4:])
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(archive.read(name))
            count += 1
    if count < 50:
        raise RuntimeError("The LTX pipelines archive had an unexpected layout.")


def _run_install() -> None:
    s = _INSTALL
    try:
        GEN_DIR.mkdir(parents=True, exist_ok=True)
        old = read_marker() or {}
        # An earlier install that already has working CUDA PyTorch keeps it (3 GB saved); anything
        # else starts clean so a previous (possibly CPU-only) install is never mixed in.
        keep_torch = bool(old.get("ok") and old.get("cuda") and (GEN_LIBS_DIR / "torch").is_dir())
        if not keep_torch:
            shutil.rmtree(GEN_LIBS_DIR, ignore_errors=True)
        GEN_LIBS_DIR.mkdir(parents=True, exist_ok=True)
        try:
            MARKER_FILE.unlink()
        except OSError:
            pass
        s.set(step=1, message="Preparing pip...")
        _pip_command()
        if keep_torch:
            s.set(step=2, message="PyTorch with CUDA is already installed.")
        else:
            s.set(step=2, message="Downloading PyTorch with CUDA (about 3 GB)...")
            _run_pip(TORCH_PACKAGES + ["--index-url", TORCH_INDEX], "PyTorch")
        s.set(step=3, message="Installing the video libraries...")
        _run_pip(LIB_PACKAGES, "Libraries")
        torch_version = _torch_base_version()
        _run_pip(["torchaudio" + (f"=={torch_version}" if torch_version else ""), "--index-url", TORCH_INDEX],
                 "Libraries", no_deps=True)
        _run_pip(NO_DEPS_PACKAGES, "Libraries", no_deps=True)
        s.set(step=4, message="Installing the LTX video pipelines...")
        _install_ltx_sources()
        s.set(step=5, message="Checking the GPU...")
        info = probe()
        if not info.get("diffusers"):
            raise RuntimeError("diffusers could not be imported after installation.")
        if not info.get("ltx"):
            raise RuntimeError("The LTX pipelines could not be imported after installation: " + str(info.get("ltx_error")))
        if not info.get("cuda") and shutil.which("nvidia-smi"):
            raise RuntimeError(
                f"PyTorch {info.get('torch')} was installed without working CUDA support, so it cannot use your NVIDIA GPU. "
                "Update the NVIDIA driver and run the installation again."
            )
        MARKER_FILE.write_text(json.dumps({**info, "ok": True, "version": INSTALL_VERSION, "time": time.time()}), encoding="utf-8")
        s.set(state="done", message="Installed." if info.get("cuda") else "Installed, but no CUDA GPU was detected - generation will be extremely slow.")
    except Exception as exc:  # noqa: BLE001 - surfaced to the UI
        logger.exception("videogen install failed")
        s.set(state="error", error=str(exc), message="Installation failed.")
