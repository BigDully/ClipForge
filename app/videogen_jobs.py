"""Generation jobs for the local AI video generator.

One video = a list of scenes. The worker process renders each scene with the model, then this
module joins them into a single TikTok-ready 1080x1920 mp4 (optionally with a background-music
track from the library) and records it in the library history so it can be previewed, downloaded
and bulk-posted to TikTok like any other clip.

Only one generation runs at a time: it needs the whole GPU.
"""

from __future__ import annotations

import json
import logging
import os
import random
import re
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Dict, List, Optional

from pydantic import BaseModel, Field, model_validator

from . import encoders, history, music, videogen, videogen_images
from .ffmpeg_bin import ffmpeg_exe
from .paths import CLIPS_DIR, FONTS_DIR, GEN_DIR, MUSIC_DIR

logger = logging.getLogger("ai_video_clipper.videogen_jobs")

_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform.startswith("win") else 0
FINAL_W, FINAL_H, FINAL_FPS = 1080, 1920, 30
MAX_SCENES = 8
# Long, detailed prompts work better with modern video models, so the limit is generous.
MAX_PROMPT_CHARS = 20000
TERMINAL = {"done", "error", "cancelled"}


class ImageRef(BaseModel):
    """A stored reference photo (see videogen_images) and where to centre the vertical crop."""

    image_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    focus_x: float = Field(default=0.5, ge=0.0, le=1.0)
    focus_y: float = Field(default=0.4, ge=0.0, le=1.0)


class SceneRequest(BaseModel):
    prompt: str = Field(min_length=3, max_length=MAX_PROMPT_CHARS)
    # The scene starts from this photo (a character to animate, a person to bring to life).
    image: Optional[ImageRef] = None
    # Upper bound is the longest engine; each engine enforces its own maximum when a job starts.
    seconds: float = Field(default=5.0, ge=2.0, le=20.0)


class ClipPointer(BaseModel):
    clip_id: str
    index: int = Field(default=0, ge=0)


class SeriesMeta(BaseModel):
    """Which mini-series episode a video is (recorded in the library history)."""

    title: str = Field(max_length=120)
    episode: int = Field(ge=1, le=99)
    total: int = Field(ge=1, le=99)


class VideoGenRequest(BaseModel):
    scenes: List[SceneRequest] = Field(min_length=1, max_length=MAX_SCENES)
    negative_prompt: str = Field(default=videogen.DEFAULT_NEGATIVE_PROMPT, max_length=MAX_PROMPT_CHARS)
    engine: str = videogen.DEFAULT_ENGINE
    quality: str = "standard"
    seed: Optional[int] = Field(default=None, ge=0, le=2**31 - 1)
    # Start each scene from the last frame of the previous one (same subject and look).
    continuity: bool = True
    # Upscale to 1080x1920 (TikTok's native size) instead of the model's raw 720p.
    upscale: bool = True
    music: Optional[str] = None
    music_volume: float = Field(default=0.6, ge=0.0, le=1.0)
    title: Optional[str] = Field(default=None, max_length=120)
    # Text burned in at the top of the video (e.g. "PARTIE 2/6" for a series episode).
    badge: Optional[str] = Field(default=None, max_length=60)
    # Start the first scene from the last frame of an earlier video (engines with start_image).
    start_from_clip: Optional[ClipPointer] = None
    series: Optional[SeriesMeta] = None
    # Required when any scene starts from a photo: the person using it confirms they have the right
    # to (it is themselves, or the people shown agreed). An acknowledgement, not a content filter.
    photo_rights: bool = False

    @model_validator(mode="after")
    def _photos_need_the_acknowledgement(self):
        if any(s.image for s in self.scenes) and not self.photo_rights:
            raise ValueError("Confirm that you have the right to use the photo(s): they are yours, or the people shown agreed.")
        return self


class VideoGenJob:
    def __init__(self, req: VideoGenRequest) -> None:
        self.id = uuid.uuid4().hex
        self.req = req
        self.engine = videogen.get_engine(req.engine)
        self.quality = self.engine.qualities.get(req.quality) or self.engine.qualities["standard"]
        self.created = time.time()
        self.status = "queued"  # queued | loading | generating | encoding | done | error | cancelled
        self.message = "Waiting..."
        self.progress = 0.0
        self.scene = 0
        self.scene_count = len(req.scenes)
        self.error = ""
        self.clip: Optional[dict] = None
        self.eta_seconds: Optional[float] = None
        self.cancelled = False
        self.proc: Optional[subprocess.Popen] = None
        self._lock = threading.Lock()
        self._steps_done = 0
        self._scene_ticks = 0
        self._bars_done = 0          # finished progress bars (LTX: stage 1 and stage 2 of each window)
        self._scene_frames: List[int] = []
        self._steps_total = self.quality.steps * self.scene_count
        self._gen_started: Optional[float] = None

    def set(self, **fields) -> None:
        with self._lock:
            if self.status in TERMINAL:
                return
            for k, v in fields.items():
                setattr(self, k, v)

    def finish(self, status: str, **fields) -> None:
        with self._lock:
            if self.status in TERMINAL:
                return
            self.status = status
            for k, v in fields.items():
                setattr(self, k, v)

    def cancel(self) -> None:
        self.cancelled = True
        proc = self.proc
        if proc and proc.poll() is None:
            try:
                proc.kill()
            except OSError:
                pass
        self.finish("cancelled", message="Cancelled.")

    def snapshot(self) -> dict:
        with self._lock:
            snap = {
                "id": self.id, "status": self.status, "message": self.message,
                "progress": round(self.progress, 4), "scene": self.scene, "scene_count": self.scene_count,
                "error": self.error, "clip": self.clip, "eta_seconds": self.eta_seconds,
                "steps_done": self._steps_done, "steps_total": self._steps_total,
            }
        if snap["status"] == "loading":
            eng = self.engine
            snap["download"] = {
                "downloaded_gb": round(videogen.model_downloaded_gb(eng), 1), "total_gb": eng.size_gb,
                "needed": not videogen.model_ready(eng),
            }
        return snap


_JOBS: Dict[str, VideoGenJob] = {}
_LOCK = threading.Lock()
_KEEP_MAX = 20


class Busy(RuntimeError):
    pass


def get_job(job_id: str) -> Optional[VideoGenJob]:
    with _LOCK:
        return _JOBS.get(job_id)


def active_job() -> Optional[VideoGenJob]:
    with _LOCK:
        for job in _JOBS.values():
            if job.status not in TERMINAL:
                return job
    return None


def start_job(req: VideoGenRequest) -> VideoGenJob:
    if not videogen.is_installed():
        raise RuntimeError("The video generator is not installed yet.")
    if req.engine not in videogen.ENGINES:
        raise ValueError(f"Unknown video engine '{req.engine}'.")
    engine = videogen.ENGINES[req.engine]
    too_long = [s.seconds for s in req.scenes if s.seconds > engine.max_seconds]
    if too_long:
        raise ValueError(f"{engine.label} makes scenes of at most {engine.max_seconds:g} s (asked for {max(too_long):g} s).")
    photos = [s.image for s in req.scenes if s.image]
    if photos:
        if not engine.start_image:
            raise ValueError(f"{engine.label} cannot start a scene from a photo.")
        for ref in photos:
            if videogen_images.image_path(ref.image_id) is None:
                raise ValueError("A photo used in this video no longer exists. Upload it again.")
    if req.start_from_clip is not None:
        if not engine.start_image:
            raise ValueError(f"{engine.label} cannot continue a scene from an earlier video.")
        prev = history.clip_path(req.start_from_clip.clip_id, req.start_from_clip.index)
        if prev is None or not prev.exists():
            raise ValueError("The video to continue from no longer exists.")
    if req.music is not None and req.music != "" and _music_path(req.music) is None:
        raise ValueError("That music track was not found in the library.")
    with _LOCK:
        if any(j.status not in TERMINAL for j in _JOBS.values()):
            raise Busy("A video is already being generated. Wait for it to finish (it uses the whole GPU).")
        job = VideoGenJob(req)
        if len(_JOBS) >= _KEEP_MAX:
            oldest = min(_JOBS, key=lambda k: _JOBS[k].created)
            _JOBS.pop(oldest, None)
        _JOBS[job.id] = job
    threading.Thread(target=_run, args=(job,), daemon=True, name="videogen").start()
    return job


def _music_path(name: str) -> Optional[Path]:
    if not name or Path(name).name != name:
        return None
    p = MUSIC_DIR / name
    return p if p.is_file() and p.suffix.lower() in music.ALLOWED_MUSIC_EXTS else None


def _run(job: VideoGenJob) -> None:
    work = GEN_DIR / "work" / job.id
    try:
        work.mkdir(parents=True, exist_ok=True)
        scene_files = _run_worker(job, work)
        if job.cancelled:
            return
        job.set(status="encoding", message="Assembling the final video...", progress=0.95, eta_seconds=None)
        clip = _assemble(job, scene_files)
        job.finish("done", message="Your video is ready.", progress=1.0, clip=clip, eta_seconds=None)
    except Exception as exc:  # noqa: BLE001 - reported on the job, never kills the server
        if job.cancelled:
            return
        logger.exception("[%s] video generation failed", job.id)
        job.finish("error", error=str(exc), message="Generation failed.")
    finally:
        import shutil

        shutil.rmtree(work, ignore_errors=True)


def _run_worker(job: VideoGenJob, work: Path) -> List[str]:
    req, eng, q = job.req, job.engine, job.quality
    base_seed = req.seed if req.seed is not None else random.randint(0, 2**31 - 1)
    spec = {
        "engine_kind": eng.kind, "width": q.width, "height": q.height, "fps": eng.fps, "steps": q.steps,
        "guidance": eng.guidance, "negative_prompt": req.negative_prompt, "continuity": req.continuity,
        "out_dir": str(work), "ffmpeg": ffmpeg_exe(),
        "scenes": [
            {"prompt": s.prompt.strip(), "frames": videogen.frames_for(min(s.seconds, eng.max_seconds), eng.fps, eng.frame_grid),
             "seed": base_seed + i}
            for i, s in enumerate(req.scenes)
        ],
    }
    if eng.kind == "ltx":
        spec["ltx"] = {
            "checkpoint": list(videogen.LTX_CHECKPOINT), "upsampler": list(videogen.LTX_UPSAMPLER),
            "gemma_repo": videogen.LTX_GEMMA_REPO, "gemma_patterns": videogen.LTX_GEMMA_PATTERNS,
        }
        # "cpu" pins the weights in system RAM (needs far more RAM than a 32 GB PC has for the 24 GB
        # text encoder); "none" keeps them on the GPU, where fp8 makes the 22B model fit in 32 GB.
        spec["offload"] = os.environ.get("CLIPFORGE_LTX_OFFLOAD", "none")
        spec["window_frames"] = int(os.environ.get("CLIPFORGE_LTX_WINDOW", q.window))
        spec["carry_frames"] = int(os.environ.get("CLIPFORGE_LTX_CARRY", q.carry))
        spec["quantization"] = os.environ.get("CLIPFORGE_LTX_QUANT", "fp8-cast")
    else:
        spec["repo"] = eng.repos[0]
    if req.start_from_clip is not None:
        prev = history.clip_path(req.start_from_clip.clip_id, req.start_from_clip.index)
        start_png = work / "start_image.png"
        grab = subprocess.run(
            [ffmpeg_exe(), "-y", "-hide_banner", "-loglevel", "error", "-sseof", "-0.2", "-i", str(prev),
             "-update", "1", "-q:v", "1", str(start_png)],
            capture_output=True, creationflags=_NO_WINDOW,
        )
        if grab.returncode != 0 or not start_png.exists():
            raise RuntimeError("Could not read the last frame of the previous episode.")
        spec["start_image"] = str(start_png)
    for i, sc in enumerate(req.scenes):
        if sc.image:
            spec["scenes"][i]["image"] = str(videogen_images.crop_to(
                sc.image.image_id, q.width, q.height, sc.image.focus_x, sc.image.focus_y, work / f"photo_{i}.png"))
    job._scene_frames = [sc["frames"] for sc in spec["scenes"]]
    spec_path = work / "spec.json"
    spec_path.write_text(json.dumps(spec), encoding="utf-8")
    log_path = GEN_DIR / "last_generation.log"
    job.set(status="loading", message="Starting the generator...", progress=0.01)

    with open(log_path, "w", encoding="utf-8", errors="replace") as log:
        proc = subprocess.Popen(
            [videogen.gen_python(), str(videogen.WORKER_FILE), str(spec_path)],
            stdout=subprocess.PIPE, stderr=log, text=True, encoding="utf-8", errors="replace",
            env=videogen.worker_env(), creationflags=_NO_WINDOW,
        )
        job.proc = proc
        scene_files: List[str] = []
        worker_error = ""
        done = False
        assert proc.stdout is not None
        for line in proc.stdout:
            if not line.startswith("CFGEN "):
                continue
            try:
                ev = json.loads(line[6:])
            except ValueError:
                continue
            kind = ev.get("event")
            if kind == "loading":
                job.set(status="loading", message=ev.get("message", "Loading the model..."))
            elif kind == "scene_start":
                job._scene_ticks = 0
                job._bars_done = 0
                job.set(status="generating", scene=ev.get("scene", 0) + 1,
                        message=f"Generating scene {ev.get('scene', 0) + 1} of {job.scene_count}...")
                if job._gen_started is None:
                    job._gen_started = time.time()
            elif kind == "step":
                _on_step(job, ev)
            elif kind == "tick":
                _on_tick(job, ev)
            elif kind == "scene_done":
                scene_files.append(ev["file"])
            elif kind == "warning":
                logger.warning("[%s] %s", job.id, ev.get("message"))
                job.set(message=str(ev.get("message", ""))[:160])
            elif kind == "error":
                worker_error = ev.get("message", "")
            elif kind == "done":
                done = True
        code = proc.wait()
        job.proc = None

    if job.cancelled:
        return []
    if code != 0 or not done:
        raise RuntimeError(worker_error or _log_tail(log_path) or f"The generator exited with code {code}.")
    return scene_files


def _ltx_windows(frames: int, window: int = 97, carry: int = 25) -> int:
    """How many overlapping windows LTX needs for a scene of ``frames`` frames."""
    if frames <= window:
        return 1
    return -(-(frames - window) // max(1, window - carry)) + 1


def _on_tick(job: VideoGenJob, ev: dict) -> None:
    """LTX reports raw progress-bar ticks. Every window runs two bars (half-size pass, then the
    1080p refinement), so progress inside a scene is (finished bars + this bar) / (2 x windows)."""
    scene = max(0, job.scene - 1)
    n, total = int(ev.get("n", 0)), int(ev.get("total", 1)) or 1
    if n >= total:
        job._bars_done += 1
        part = 0.0
    else:
        part = n / total
    frames = job._scene_frames[scene] if scene < len(job._scene_frames) else 0
    expected = 2 * _ltx_windows(frames, job.quality.window, job.quality.carry)
    fraction = min(1.0, (job._bars_done + part) / expected)
    _on_step(job, {"scene": scene, "step": fraction * job.quality.steps, "steps": job.quality.steps})


def _on_step(job: VideoGenJob, ev: dict) -> None:
    scene = int(ev.get("scene", 0))
    step = int(ev.get("step", 0))
    steps = int(ev.get("steps", 1)) or 1
    done = scene * steps + step
    total = job._steps_total or 1
    eta = None
    if job._gen_started and done > 1:
        elapsed = time.time() - job._gen_started
        eta = round(elapsed / done * (total - done), 0)
    job.set(_steps_done=done, progress=0.05 + 0.9 * done / total, eta_seconds=eta)


def _log_tail(path: Path, lines: int = 8) -> str:
    try:
        text = path.read_text(encoding="utf-8", errors="replace").strip().splitlines()
    except OSError:
        return ""
    return "\n".join(text[-lines:])


# ----------------------------------------------------------------- final assembly


def _ff_path(path: str) -> str:
    """A file path as ffmpeg filter option text (forward slashes, escaped drive colon)."""
    return str(path).replace("\\", "/").replace(":", "\\:")


def _badge_filter(text_file: str, font_file: str) -> str:
    return (
        f"drawtext=fontfile='{_ff_path(font_file)}':textfile='{_ff_path(text_file)}':"
        "fontsize=h/30:fontcolor=white:box=1:boxcolor=black@0.55:boxborderw=24:"
        "x=(w-text_w)/2:y=h*0.075"
    )


def badge_font() -> Optional[str]:
    """A bold font for the series badge: one of the bundled caption fonts, else a system one."""
    for name in ("Anton-Regular.ttf", "BebasNeue-Regular.ttf", "Montserrat.ttf", "Roboto-Bold.ttf"):
        p = FONTS_DIR / name
        if p.is_file():
            return str(p)
    for candidate in ("C:/Windows/Fonts/arialbd.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
                      "/System/Library/Fonts/Supplemental/Arial Bold.ttf"):
        if os.path.isfile(candidate):
            return candidate
    return None


def build_ffmpeg_args(
    scene_files: List[str], out_path: str, *, upscale: bool, music_file: Optional[str],
    music_volume: float, duration: float, hardware: bool, scene_audio: bool = False,
    badge_file: Optional[str] = None, badge_font: Optional[str] = None,
) -> List[str]:
    """Join the scenes into one video. ``scene_audio``: the scenes carry the model's own sound
    (LTX), which is kept and, if a music track is chosen, mixed under it."""
    n = len(scene_files)
    args = [ffmpeg_exe(), "-y", "-hide_banner", "-loglevel", "error"]
    for f in scene_files:
        args += ["-i", f]
    if scene_audio and n > 1:
        pairs = "".join(f"[{i}:v][{i}:a]" for i in range(n))
        vf = f"{pairs}concat=n={n}:v=1:a=1[cat][sa]"
    elif n > 1:
        vf = "".join(f"[{i}:v]" for i in range(n)) + f"concat=n={n}:v=1:a=0[cat]"
    else:
        vf = "[0:v]null[cat]"
        if scene_audio:
            vf += ";[0:a]anull[sa]"
    if upscale:
        vf += (f";[cat]scale={FINAL_W}:{FINAL_H}:force_original_aspect_ratio=increase:flags=lanczos,"
               f"crop={FINAL_W}:{FINAL_H},fps={FINAL_FPS},format=yuv420p[v]")
    else:
        vf += f";[cat]fps={FINAL_FPS},format=yuv420p[v]"
    if badge_file and badge_font:
        vf = vf.replace("[v]", "," + _badge_filter(badge_file, badge_font) + "[v]", 1)
    maps = ["-map", "[v]"]
    has_audio = scene_audio or bool(music_file)
    if music_file:
        args += ["-stream_loop", "-1", "-i", music_file]
        fade = max(0.0, duration - 1.5)
        vf += f";[{n}:a]volume={music_volume:.2f},afade=t=out:st={fade:.2f}:d=1.5[m]"
        if scene_audio:
            vf += ";[sa][m]amix=inputs=2:duration=first:normalize=0[a]"
        else:
            vf += ";[m]anull[a]"
        maps += ["-map", "[a]"]
    elif scene_audio:
        maps += ["-map", "[sa]"]
    args += ["-filter_complex", vf] + maps + encoders.video_args(hardware)
    if has_audio:
        args += ["-c:a", "aac", "-b:a", "192k"]
    if music_file:
        args += ["-t", f"{duration:.2f}"]
    args += ["-movflags", "+faststart", out_path]
    return args


def _assemble(job: VideoGenJob, scene_files: List[str]) -> dict:
    req = job.req
    if not scene_files:
        raise RuntimeError("The generator produced no video.")
    clip_id = uuid.uuid4().hex
    out_dir = CLIPS_DIR / clip_id
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "0.mp4"
    eng = job.engine
    duration = sum(videogen.frames_for(min(s.seconds, eng.max_seconds), eng.fps, eng.frame_grid) / eng.fps
                   for s in req.scenes)
    music_path = _music_path(req.music) if req.music else None

    badge_path = None
    font = badge_font() if (req.badge or "").strip() else None
    if font:
        badge_path = out_dir / "badge.txt"
        badge_path.write_text(req.badge.strip(), encoding="utf-8")
    elif (req.badge or "").strip():
        logger.warning("[%s] no font available for the badge; rendering without it", job.id)

    def run(hardware: bool) -> subprocess.CompletedProcess:
        args = build_ffmpeg_args(
            scene_files, str(out_path), upscale=req.upscale, music_file=str(music_path) if music_path else None,
            music_volume=req.music_volume, duration=duration, hardware=hardware, scene_audio=eng.has_audio,
            badge_file=str(badge_path) if badge_path else None, badge_font=font,
        )
        return subprocess.run(args, capture_output=True, text=True, encoding="utf-8", errors="replace", creationflags=_NO_WINDOW)

    proc = None
    if encoders.use_hardware():
        proc = run(True)
        if proc.returncode != 0:
            encoders.disable_hardware((proc.stderr or "")[-200:])
            proc = None
    if proc is None:
        proc = run(False)
    if proc.returncode != 0 or not out_path.exists():
        raise RuntimeError("Could not assemble the final video: " + (proc.stderr or "")[-400:])

    if badge_path:
        try:
            badge_path.unlink()
        except OSError:
            pass
    first = req.scenes[0].prompt.strip()
    title = (req.title or "").strip() or (first[:60] + ("…" if len(first) > 60 else ""))
    slug = re.sub(r"[^A-Za-z0-9]+", "-", title).strip("-")[:40] or "video"
    clip = {
        "index": 0, "title": title, "start": 0, "end": round(duration, 2),
        "url": f"/clips/{clip_id}/0.mp4", "score": None, "reason": None, "auto_reframed": False,
        "language": None, "filename": f"ai-{slug}.mp4", "generated": True,
    }
    history.add_entry(
        clip_id=clip_id,
        source=first,
        source_type="generated",
        settings={
            "engine": job.engine.id, "quality": job.quality.id, "audio": eng.has_audio, "scenes": [s.prompt for s in req.scenes],
            "negative_prompt": req.negative_prompt, "continuity": req.continuity, "music": req.music,
            "badge": req.badge, "series": req.series.model_dump() if req.series else None,
            "photos": [i + 1 for i, s in enumerate(req.scenes) if s.image],
        },
        clips=[clip],
    )
    return {**clip, "clip_id": clip_id}
