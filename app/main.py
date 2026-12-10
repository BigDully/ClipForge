"""FastAPI app wiring the local pipeline together.

Startup loads the whisper model once and ensures the bundled font exists. The
heavy pipeline (download -> transcribe -> select -> render) runs on a background
thread as a :class:`~app.jobs.Job` so the request returns instantly; the
frontend then streams live progress over Server-Sent Events. Every domain error
is captured on the job (and surfaced in the stream) so the server never crashes.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import subprocess
import sys
import threading
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import captions, commercial, fonts, history, jobs, live, mood, music, prefetch, pretranscribe, reframe, series, tiktok, tiktok_jobs, transcriber, uploads, videogen, videogen_images, videogen_jobs
from .clipper import ClipOptions, generate_clip
from .ffmpeg_bin import ffmpeg_available
from .jobs import TERMINAL_STATUSES
from .models import (
    ClipGenerationError,
    Device,
    GenerateRequest,
    InvalidVideoURLError,
    TranscriptionError,
    validate_http_url,
)
from .paths import CLIPS_DIR, FONTS_DIR, MUSIC_DIR, STATIC_DIR, WEB_DIST_DIR, ensure_dirs

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("ai_video_clipper")


def _load_model_background() -> None:
    """Load whisper off the startup path (see lifespan() for why)."""
    try:
        transcriber.load_model()
        logger.info(
            "Startup complete. Whisper '%s' on %s. No external AI APIs are used.",
            transcriber.get_model_size(),
            transcriber.get_device(),
        )
    except Exception:  # noqa: BLE001 - status already recorded by transcriber
        logger.exception("Background whisper model load failed.")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Create dirs, ensure the font, and start loading whisper.

    The model load runs on a background thread rather than blocking startup:
    on first run it also downloads the model (up to ~3GB), and a server that
    isn't accepting connections yet looks like a dead install rather than a
    progress bar. Starting immediately lets the frontend poll
    /api/model-status and show real download progress instead of a refused
    connection.
    """
    ensure_dirs()
    live.cleanup_orphans()
    fonts.ensure_fonts()
    if not ffmpeg_available():
        logger.warning(
            "ffmpeg was not found - clips cannot be rendered. Install it, or run "
            "`pip install imageio-ffmpeg`, or set CLIPFORGE_FFMPEG to its path."
        )
    threading.Thread(target=_load_model_background, daemon=True).start()
    yield
    live.stop_all()  # do not leave streamlink/ffmpeg recorders running after shutdown


app = FastAPI(title="ClipForge", version="1.4.0", lifespan=lifespan)

# This API can delete files and open Explorer, so it must only answer the app's
# own pages. (1) CORS: only localhost origins - any port, so the Vite dev server
# works - plus anything listed in CLIPFORGE_ALLOWED_ORIGINS. (2) Host check: a
# malicious site can point its own domain at 127.0.0.1 ("DNS rebinding") and
# become same-origin with this server; rejecting foreign Host headers stops that.
# To reach the app from another device, add its hostname/IP to
# CLIPFORGE_ALLOWED_HOSTS (comma-separated) and start uvicorn with --host 0.0.0.0.
def _env_list(name: str) -> list[str]:
    return [v.strip() for v in os.environ.get(name, "").split(",") if v.strip()]


app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$",
    allow_origins=_env_list("CLIPFORGE_ALLOWED_ORIGINS"),
    allow_methods=["*"],
    allow_headers=["*"],
)
app.add_middleware(
    TrustedHostMiddleware,
    allowed_hosts=["localhost", "127.0.0.1", *_env_list("CLIPFORGE_ALLOWED_HOSTS")],
)

# Serve generated clips so the frontend can preview/download them.
app.mount("/clips", StaticFiles(directory=str(CLIPS_DIR)), name="clips")
# Reference photos uploaded for the video generator (thumbnails in the UI).
app.mount("/gen-images", StaticFiles(directory=str(videogen_images.IMAGES_DIR)), name="gen-images")
# Serve caption fonts so the UI can @font-face them for an accurate live preview.
app.mount("/fonts", StaticFiles(directory=str(FONTS_DIR)), name="fonts")
# Serve the music library so the UI can preview tracks with an <audio> element.
app.mount("/music", StaticFiles(directory=str(MUSIC_DIR)), name="music")
# Serve the built React dashboard's hashed JS/CSS bundles (web/dist/assets) when a
# production build exists, so the backend can serve the React app at "/" directly.
if (WEB_DIST_DIR / "assets").is_dir():
    app.mount("/assets", StaticFiles(directory=str(WEB_DIST_DIR / "assets")), name="assets")


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "device": transcriber.get_device(),
        "ffmpeg": ffmpeg_available(),
    }


@app.get("/api/model-status")
def model_status() -> dict:
    """Whisper load/download progress — polled by the frontend's first-run
    splash screen so a multi-GB model download reads as progress, not a
    stuck/broken app."""
    return transcriber.model_status()


@app.get("/api/caption-styles")
def caption_styles() -> list[dict]:
    """Return the caption style presets for the UI (chips + live preview)."""
    return captions.get_presets_for_api()


@app.get("/api/devices")
def devices() -> dict:
    """Report compute devices the UI may offer for transcription.

    Lets the frontend enable/disable the GPU option and show the active device.
    """
    return {
        "devices": transcriber.available_devices(),
        "default": transcriber.get_device(),
        "cuda_available": transcriber.cuda_available(),
        "gpu_name": transcriber.gpu_name(),
        "model_size": transcriber.get_model_size(),
    }


@app.post("/api/warmup")
def warmup(device: Device = Device.AUTO) -> dict:
    """Load the Whisper model on the chosen device and report readiness.

    The frontend calls this when the user changes the Compute dropdown so it can
    show a live "loading / ready / failed" status. Loads are cached per device,
    so re-selecting a warm device returns instantly.
    """
    already = device.value != "auto" and transcriber.is_loaded(device.value)
    try:
        transcriber.load_model(device.value)
        return {
            "status": "ready",
            "device": transcriber.get_device(),
            "model_size": transcriber.get_model_size(),
            "cached": already,
        }
    except TranscriptionError as exc:
        return {"status": "error", "device": device.value, "message": str(exc)}


@app.post("/api/upload")
def upload(file: UploadFile = File(...)) -> dict:
    """Accept a video file from the user's machine and return an upload reference.

    The returned ``upload_id`` is then passed to ``POST /api/generate`` instead of
    a ``video_url``. Runs in the threadpool (sync def) so streaming a large file
    to disk doesn't block the event loop.
    """
    try:
        info = uploads.save_upload(file.filename, file.file)
    except InvalidVideoURLError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    finally:
        file.file.close()
    return {"status": "ok", **info}


@app.get("/api/fonts")
def get_fonts() -> dict:
    """List caption fonts the UI can offer (bundled trending set + user uploads)."""
    return fonts.list_fonts()


@app.post("/api/fonts/upload")
def upload_font(file: UploadFile = File(...)) -> dict:
    """Accept a user .ttf/.otf font and register it for use in captions."""
    try:
        info = fonts.save_user_font(file.filename, file.file)
    except InvalidVideoURLError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    finally:
        file.file.close()
    return {"status": "ok", **info}


@app.get("/api/music")
def get_music() -> dict:
    """List background-music tracks (files in assets/music + uploads)."""
    return {"tracks": music.list_tracks()}


@app.post("/api/music/upload")
def upload_music(file: UploadFile = File(...)) -> dict:
    """Accept a user audio file and add it to the background-music library."""
    try:
        info = music.save_track(file.filename, file.file)
    except InvalidVideoURLError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    finally:
        file.file.close()
    return {"status": "ok", **info}


class PrefetchRequest(BaseModel):
    """Body for POST /api/prefetch — start fetching a URL video in the background."""

    video_url: str
    source_max_height: Optional[int] = Field(default=None, ge=240, le=4320)


@app.post("/api/prefetch")
def prefetch_start(req: PrefetchRequest) -> dict:
    """Begin downloading a URL video ahead of time and return a prefetch id.

    The frontend calls this when the user reaches Step 2 with a pasted link, then
    polls ``GET /api/prefetch/{id}`` for progress. When done, the returned
    ``download_id`` is passed to ``/api/generate`` so the pipeline reuses the file.
    """
    url = (req.video_url or "").strip()
    if not url:
        raise HTTPException(status_code=400, detail="No video URL was provided.")
    try:
        url = validate_http_url(url)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    pf = prefetch.start(url, req.source_max_height)
    return {"prefetch_id": pf.id, **pf.snapshot()}


@app.get("/api/prefetch/{prefetch_id}")
def prefetch_status(prefetch_id: str) -> dict:
    """Return the current progress/result of a background prefetch."""
    pf = prefetch.get(prefetch_id)
    if pf is None:
        raise HTTPException(status_code=404, detail="Unknown prefetch id.")
    return pf.snapshot()


class PretranscribeRequest(BaseModel):
    """Body for POST /api/pretranscribe — transcribe a ready video in the background."""

    source_id: str
    device: Device = Device.AUTO
    language: Optional[str] = None


@app.post("/api/pretranscribe")
def pretranscribe_start(req: PretranscribeRequest) -> dict:
    """Begin transcribing an already-downloaded/uploaded video ahead of Generate.

    Called once the video is on disk (download finished, or an upload). The
    result is cached by source id, so the Generate pipeline reuses it and skips
    the transcribe stage. The frontend polls ``GET /api/pretranscribe/{id}``.
    """
    source_id = (req.source_id or "").strip()
    if not source_id:
        raise HTTPException(status_code=400, detail="No source id was provided.")
    job = pretranscribe.start(source_id, req.device.value, req.language)
    return {"pretranscribe_id": job.id, **job.snapshot()}


@app.get("/api/pretranscribe/{job_id}")
def pretranscribe_status(job_id: str) -> dict:
    """Return the current progress/result of a background pre-transcription."""
    job = pretranscribe.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Unknown pretranscribe id.")
    return job.snapshot()


@app.get("/api/download/{download_id}/video")
def download_file(download_id: str) -> FileResponse:
    """Stream a prefetched video file so the Step-2 preview can swap from the
    embeddable player to the real downloaded file once it's ready.

    The id is resolved via the same ``downloads/<id>.*`` glob used for uploads,
    so it can never reach a file outside the downloads directory. FileResponse
    serves Range requests, so the ``<video>`` element can seek/stream normally.
    """
    try:
        path = uploads.resolve_upload(download_id)
    except InvalidVideoURLError:
        raise HTTPException(status_code=404, detail="Downloaded video not found.")
    return FileResponse(str(path))


class ClipRef(BaseModel):
    """Reference to one generated clip."""

    clip_id: str
    index: int


@app.get("/api/history")
def get_history() -> list:
    """All past generations and their clips, newest first (for the Clips panel)."""
    return history.list_entries()


@app.delete("/api/clip/{clip_id}/{index}")
def delete_clip(clip_id: str, index: int) -> dict:
    """Remove one generated clip (deletes the file and drops it from history)."""
    if history.clip_path(clip_id, index) is None:
        raise HTTPException(status_code=400, detail="Invalid clip reference.")
    deleted = history.remove_clip(clip_id, index)
    return {"status": "ok", "deleted": deleted}


class ReframeRequest(BaseModel):
    """Body for POST /api/clip/{clip_id}/{index}/reframe."""

    keyframes: list[dict] = Field(
        default_factory=list,
        description="Manual crop keyframes: [{time, pos_x, pos_y}, ...]. Empty "
        "list resets to the default centred crop.",
    )


@app.get("/api/clip/{clip_id}/{index}/source")
def clip_source(clip_id: str, index: int) -> FileResponse:
    """Stream the ORIGINAL (uncropped) source segment behind one clip, for the
    Reframe Editor — it needs the full frame to let the user reposition the
    crop, not the already-cropped output."""
    recipe = reframe.get_recipe(clip_id, index)
    if recipe is None:
        raise HTTPException(
            status_code=404,
            detail="No render recipe for this clip (the server may have restarted since it was generated).",
        )
    return FileResponse(recipe["source_mp4"])


@app.get("/api/clip/{clip_id}/{index}/reframe")
def get_reframe_info(clip_id: str, index: int) -> dict:
    """The clip's trim range (start/end, seconds into the source) — the
    Reframe Editor needs this to know what span of the source video to show."""
    recipe = reframe.get_recipe(clip_id, index)
    if recipe is None:
        raise HTTPException(status_code=404, detail="No render recipe for this clip.")
    return {"start": recipe["start"], "end": recipe["end"]}


@app.post("/api/clip/{clip_id}/{index}/reframe")
def reframe_clip(clip_id: str, index: int, req: ReframeRequest) -> dict:
    """Re-render ONE clip with a manual crop-position path, in place.

    Reuses the exact recipe (source file, trim range, captions, effects,
    music, watermark) saved when the clip was first generated — only the crop
    keyframes change, and only this one file is touched.
    """
    if history.clip_path(clip_id, index) is None:
        raise HTTPException(status_code=400, detail="Invalid clip reference.")
    recipe = reframe.get_recipe(clip_id, index)
    if recipe is None:
        raise HTTPException(
            status_code=404,
            detail="No render recipe for this clip (the server may have restarted since it was generated).",
        )
    opts = ClipOptions(
        clip_id=clip_id,
        index=index,
        reframe=req.keyframes or None,
        **recipe["opts_kwargs"],
    )
    try:
        generate_clip(Path(recipe["source_mp4"]), recipe["start"], recipe["end"], opts)
    except ClipGenerationError as exc:
        raise HTTPException(status_code=500, detail=str(exc))
    return {"status": "ok", "url": f"/clips/{clip_id}/{index}.mp4?v={uuid.uuid4().hex[:8]}"}


@app.post("/api/reveal")
def reveal_clip(ref: ClipRef) -> dict:
    """Open the clip's folder in the OS file manager with the file selected.

    Local-only convenience (this app runs on the user's own machine). The path is
    validated to live under the clips directory before anything is launched.
    """
    path = history.clip_path(ref.clip_id, ref.index)
    if path is None or not path.exists():
        raise HTTPException(status_code=404, detail="Clip not found on disk.")
    try:
        if sys.platform.startswith("win"):
            # explorer returns a non-zero exit code even on success — ignore it.
            subprocess.run(["explorer", "/select,", str(path)], check=False)
        elif sys.platform == "darwin":
            subprocess.run(["open", "-R", str(path)], check=False)
        else:
            subprocess.run(["xdg-open", str(path.parent)], check=False)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"Could not open the folder: {exc}")
    return {"status": "ok"}


class TikTokAppRequest(BaseModel):
    """Body for POST /api/tiktok/app — the user's own TikTok developer app credentials."""

    client_key: str
    client_secret: str


@app.get("/api/tiktok/status")
def tiktok_status() -> dict:
    """Whether a TikTok developer app is configured and whether an account is connected."""
    return {"app_configured": tiktok.app_configured(), "account": tiktok.get_account()}


@app.post("/api/tiktok/app")
def tiktok_save_app(req: TikTokAppRequest) -> dict:
    """Save the user's TikTok developer app credentials (see README for how to get one)."""
    try:
        tiktok.save_app_credentials(req.client_key, req.client_secret)
    except tiktok.TikTokError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return {"status": "ok"}


@app.delete("/api/tiktok/app")
def tiktok_delete_app() -> dict:
    """Forget the TikTok app credentials (and any account connected through them)."""
    tiktok.clear_app_credentials()
    return {"status": "ok"}


@app.post("/api/tiktok/login/start")
def tiktok_login_start() -> dict:
    """Open the system browser to TikTok's login; poll GET /api/tiktok/login/status/{state}."""
    try:
        return tiktok.start_login()
    except tiktok.TikTokError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/api/tiktok/login/status/{state}")
def tiktok_login_status(state: str) -> dict:
    return tiktok.login_status(state)


@app.delete("/api/tiktok/account")
def tiktok_disconnect() -> dict:
    tiktok.disconnect_account()
    return {"status": "ok"}


class TikTokPostBatchRequest(BaseModel):
    """Body for POST /api/tiktok/post-batch — post several clips with one shared caption."""

    clips: list[ClipRef] = Field(min_length=1)
    caption: str = Field(default="", max_length=4000)
    # Optional: one caption per clip (same order), e.g. "Part 3/6" for a mini-series. Overrides ``caption``.
    captions: Optional[list[str]] = None
    privacy_level: Optional[str] = Field(
        default=None,
        description="One of the levels TikTok's creator-info query allows for this account "
        "(e.g. PUBLIC_TO_EVERYONE, SELF_ONLY). None picks the most public one available.",
    )


@app.post("/api/tiktok/post-batch")
def tiktok_post_batch(req: TikTokPostBatchRequest) -> dict:
    """Post every listed clip to the connected TikTok account with one shared caption.

    Each clip uploads independently — one failing does not stop the others. The
    frontend polls GET /api/tiktok/post-batch/{id} for live per-clip status.
    """
    if tiktok.get_account() is None:
        raise HTTPException(status_code=400, detail="Connect a TikTok account first.")
    for ref in req.clips:
        if history.clip_path(ref.clip_id, ref.index) is None:
            raise HTTPException(status_code=400, detail="Invalid clip reference.")
    if req.captions is not None and len(req.captions) != len(req.clips):
        raise HTTPException(status_code=400, detail="captions must have one entry per clip.")
    refs = [(c.clip_id, c.index) for c in req.clips]
    batch = tiktok_jobs.start_batch(refs, req.caption, req.privacy_level, req.captions)
    return {"batch_id": batch.id}


@app.get("/api/tiktok/post-batch/{batch_id}")
def tiktok_post_batch_status(batch_id: str) -> dict:
    batch = tiktok_jobs.get_batch(batch_id)
    if batch is None:
        raise HTTPException(status_code=404, detail="Unknown post batch id.")
    return batch.snapshot()


@app.post("/api/tiktok/post-batch/{batch_id}/cancel")
def tiktok_post_batch_cancel(batch_id: str) -> dict:
    batch = tiktok_jobs.get_batch(batch_id)
    if batch is None:
        raise HTTPException(status_code=404, detail="Unknown post batch id.")
    batch.cancel()
    return {"status": "ok"}


# --- Local AI video generator ------------------------------------------------------------


@app.get("/api/videogen/status")
def videogen_status() -> dict:
    """Install state, GPU info, model download state and the available quality presets."""
    snap = videogen.status()
    active = videogen_jobs.active_job()
    snap["active_job"] = active.id if active else None
    return snap


@app.post("/api/videogen/install")
def videogen_install() -> dict:
    """Install torch + diffusers on demand (about 5 GB). Poll /api/videogen/status."""
    return videogen.start_install()


@app.post("/api/videogen/install/cancel")
def videogen_install_cancel() -> dict:
    videogen.cancel_install()
    return {"status": "ok"}


@app.post("/api/videogen/image")
def videogen_image(file: UploadFile = File(...)) -> dict:
    """Upload a reference photo (a character to animate, a person to bring to life)."""
    try:
        return videogen_images.save_upload(file.filename, file.file)
    except videogen_images.InvalidImageError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/videogen/generate")
def videogen_generate(req: videogen_jobs.VideoGenRequest) -> dict:
    try:
        job = videogen_jobs.start_job(req)
    except videogen_jobs.Busy as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    except (RuntimeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return {"job_id": job.id}


@app.get("/api/videogen/jobs/{job_id}")
def videogen_job(job_id: str) -> dict:
    job = videogen_jobs.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Unknown generation id.")
    return job.snapshot()


@app.post("/api/videogen/jobs/{job_id}/cancel")
def videogen_cancel(job_id: str) -> dict:
    job = videogen_jobs.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Unknown generation id.")
    job.cancel()
    return {"status": "ok"}


# --- Viral mini-series ---------------------------------------------------------------------


@app.get("/api/series/info")
def series_info() -> dict:
    """Whether a local language model is available to write scripts, and the genre presets."""
    model = series.llm_model()
    return {"llm": model, "genres": [{"id": k, "label": v[0]} for k, v in series.GENRES.items()]}


@app.post("/api/series/script")
def series_script(req: series.ScriptRequest) -> dict:
    """Write a whole mini-series script (title, style bible, episodes with scenes) locally."""
    try:
        return series.write_script(req)
    except series.ScriptError as exc:
        raise HTTPException(status_code=502, detail=str(exc))


@app.post("/api/series/generate")
def series_generate(req: series.SeriesRequest) -> dict:
    try:
        run = series.start_run(req)
    except videogen_jobs.Busy as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    except (RuntimeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return {"run_id": run.id}


@app.get("/api/series/runs/{run_id}")
def series_run(run_id: str) -> dict:
    run = series.get_run(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail="Unknown series run id.")
    return run.snapshot()


@app.post("/api/series/runs/{run_id}/cancel")
def series_cancel(run_id: str) -> dict:
    run = series.get_run(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail="Unknown series run id.")
    run.cancel()
    return {"status": "ok"}


# --------------------------------------------------------------------------- #
# Live mode (Twitch / Kick)
# --------------------------------------------------------------------------- #
class LiveStartRequest(BaseModel):
    channel: str = Field(description="Channel name or link (twitch.tv/x, kick.com/x).")
    platform: Optional[str] = Field(default="twitch", description="Used when only a name is given.")
    interval_min: float = Field(default=5.0, ge=1, le=30)
    max_clips: int = Field(default=2, ge=1, le=6)
    min_score: float = Field(default=55.0, ge=0, le=100)
    prefer_portrait: bool = True
    stream_layout: bool = True
    streamer_voice_only: bool = True
    max_height: int = Field(default=1080, ge=360, le=2160)
    generate: dict = Field(default_factory=dict, description="Clip settings (GenerateRequest fields).")


@app.post("/api/live/start")
def live_start(req: LiveStartRequest) -> dict:
    gen = {k: v for k, v in (req.generate or {}).items()
           if k not in ("video_url", "upload_id", "download_id", "hype", "avoid_ranges", "min_score", "num_clips", "stream_layout", "voice_profile")}
    try:
        GenerateRequest(**gen, upload_id="0" * 32)  # validate the clip settings up front
        session = live.start_session(
            req.channel, req.platform,
            live.LiveSettings(interval_min=req.interval_min, max_clips=req.max_clips, min_score=req.min_score,
                              prefer_portrait=req.prefer_portrait, stream_layout=req.stream_layout,
                              streamer_voice_only=req.streamer_voice_only,
                              max_height=req.max_height, generate=gen),
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return session.snapshot()


@app.get("/api/live")
def live_list() -> list:
    return live.list_sessions()


@app.get("/api/live/{session_id}")
def live_status(session_id: str) -> dict:
    s = live.get_session(session_id)
    if s is None:
        raise HTTPException(status_code=404, detail="Unknown live session.")
    return s.snapshot()


@app.post("/api/live/{session_id}/stop")
def live_stop(session_id: str) -> dict:
    s = live.get_session(session_id)
    if s is None:
        raise HTTPException(status_code=404, detail="Unknown live session.")
    s.stop()
    return s.snapshot()


@app.delete("/api/live/{session_id}")
def live_remove(session_id: str) -> dict:
    if not live.remove_session(session_id):
        raise HTTPException(status_code=409, detail="Stop the session first.")
    return {"status": "ok"}


@app.get("/")
def index() -> FileResponse:
    """Serve the frontend.

    Prefer the built React dashboard (web/dist) so the backend and the dev server
    show the SAME app; fall back to the legacy vanilla page only if no build exists.
    ``no-store`` keeps the browser from pinning a stale index that points at old,
    since-rebuilt asset hashes (the "old UI until hard refresh" bug).
    """
    react_index = WEB_DIST_DIR / "index.html"
    target = react_index if react_index.is_file() else (STATIC_DIR / "index.html")
    return FileResponse(str(target), headers={"Cache-Control": "no-store"})


@app.post("/api/generate")
def generate(req: GenerateRequest) -> dict:
    """Start the pipeline on a background thread and return a job id.

    The actual work (download/transcribe/select/render) runs asynchronously; the
    client subscribes to ``/api/progress/{job_id}`` for live progress and the
    final clips.
    """
    job = jobs.create_job(req)
    jobs.start_job(job)
    logger.info("[%s] job accepted", job.id)
    return {"job_id": job.id}


@app.get("/api/transcript/{source_id}")
def get_transcript(source_id: str, language: Optional[str] = None) -> dict:
    """Return the cached transcript's segments (timestamp + text) for the sidebar.

    Mirrors ``/api/music-suggest``: reads whatever pretranscribe already cached,
    falling back to the auto-detected-language transcript if a forced language
    hasn't been (re)transcribed yet.
    """
    tr = pretranscribe.cached(source_id, language) or pretranscribe.cached(source_id, None)
    if not tr:
        return {"ready": False}
    return {
        "ready": True,
        "language": tr.get("language"),
        "duration": tr.get("duration"),
        "segments": tr.get("segments") or [],
    }


@app.get("/api/commercial/{source_id}")
def commercial_passages(source_id: str, language: Optional[str] = None) -> dict:
    """Sponsored / promotional passages found in the prepared transcript.

    The same detection ``POST /api/generate`` uses when ``skip_sponsors`` is on, so a
    client can show what would be skipped before generating.
    """
    tr = pretranscribe.cached(source_id, language) or pretranscribe.cached(source_id, None)
    if not tr:
        return {"ready": False}
    return {"ready": True, "passages": commercial.detect(tr)}


@app.get("/api/music-suggest/{source_id}")
def music_suggest(source_id: str, language: Optional[str] = None) -> dict:
    """Suggest a music mood (sad/happy/romantic/…) from the prepared transcript."""
    tr = pretranscribe.cached(source_id, language) or pretranscribe.cached(source_id, None)
    if not tr:
        return {"ready": False}
    segs = tr.get("segments") or []
    text = " ".join((s.get("text") or "") for s in segs)
    return {"ready": True, **mood.suggest_mood(text)}


@app.post("/api/cancel/{job_id}")
def cancel(job_id: str) -> dict:
    """Flag a running job for cancellation; it stops at the next clip boundary."""
    job = jobs.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Unknown job id.")
    job.cancel()
    logger.info("[%s] cancel requested", job_id)
    return {"status": "cancelled"}


@app.get("/api/progress/{job_id}")
async def progress(job_id: str, request: Request) -> StreamingResponse:
    """Stream a job's progress as Server-Sent Events until it finishes."""
    job = jobs.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Unknown job id.")

    async def event_stream():
        last_rev = -1
        while True:
            snap = job.snapshot()
            if snap["rev"] != last_rev:
                last_rev = snap["rev"]
                yield f"data: {json.dumps(snap)}\n\n"
            if snap["status"] in TERMINAL_STATUSES:
                break
            if await request.is_disconnected():  # tab closed: stop polling
                break
            await asyncio.sleep(0.3)

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/api/result/{job_id}")
def result(job_id: str) -> dict:
    """Return the current snapshot of a job (useful after a stream reconnect)."""
    job = jobs.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Unknown job id.")
    return job.snapshot()


# Catch-all guard: turn any unexpected error into a clean 500 (no crash).
@app.exception_handler(Exception)
async def unhandled_exception_handler(request, exc):  # noqa: ANN001
    logger.exception("Unhandled error on %s", request.url.path)
    return JSONResponse(
        status_code=500,
        content={"detail": f"Unexpected server error: {exc}"},
    )
