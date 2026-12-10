"""Viral mini-series for TikTok: script writing and sequential episode generation.

A series is a numbered set of short vertical episodes that share one look and cast. The video
model has no memory between videos, so consistency comes from three things done here:

* a **style bible** (look, setting and the exact description of each recurring character) that is
  prepended to every scene prompt of every episode;
* **scene continuity** inside an episode, and optionally **episode continuity**: the first scene
  of episode N starts from the last frame of episode N-1;
* the same seed family for the whole series.

Scripts are written by a local language model (Ollama) following the structure that works on
TikTok - a hook in the first seconds, escalating stakes, a cliffhanger at the end of every
episode but the last - or typed by hand. Nothing here talks to an online service.
"""

from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
import uuid
from typing import Dict, List, Optional

from pydantic import BaseModel, Field, ValidationError

from . import history, videogen, videogen_jobs

logger = logging.getLogger("ai_video_clipper.series")

_OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
MAX_EPISODES = 20
SCRIPT_TIMEOUT_S = 600

# id -> (label shown in the UI, brief given to the writer)
GENRES = {
    "mystery": ("Mystery / thriller", "mystery / thriller with a slow-burn secret"),
    "romance": ("Romance drama", "romance drama with tension and betrayal"),
    "horror": ("Horror", "horror with creeping dread and a rule that must not be broken"),
    "comedy": ("Comedy", "comedy built on escalating awkward situations"),
    "scifi": ("Science fiction", "science fiction with a mind-bending discovery"),
    "fantasy": ("Fantasy", "fantasy adventure with a hidden world and a prophecy"),
    "crime": ("True crime", "true-crime style investigation with a twist"),
    "drama": ("Family drama / storytime", "emotional family / revenge drama (storytime style)"),
    "motivation": ("Inspiring underdog", "inspiring underdog story with a turning point"),
    "animals": ("Animal adventure", "cinematic animal adventure with a clear hero animal"),
}


class SceneIn(BaseModel):
    prompt: str = Field(min_length=3, max_length=videogen_jobs.MAX_PROMPT_CHARS)
    seconds: float = Field(default=5.0, ge=2.0, le=20.0)
    image: Optional[videogen_jobs.ImageRef] = None   # this scene starts from a photo


class EpisodeIn(BaseModel):
    title: str = Field(default="", max_length=120)
    scenes: List[SceneIn] = Field(min_length=1, max_length=videogen_jobs.MAX_SCENES)


class ScriptRequest(BaseModel):
    premise: str = Field(min_length=10, max_length=4000)
    genre: str = "mystery"
    episodes: int = Field(default=6, ge=1, le=MAX_EPISODES)
    scenes_per_episode: int = Field(default=3, ge=1, le=videogen_jobs.MAX_SCENES)
    scene_seconds: float = Field(default=5.0, ge=2.0, le=20.0)
    dialogue_language: str = Field(default="French", max_length=40)
    notes: str = Field(default="", max_length=2000)
    engine: str = videogen.DEFAULT_ENGINE


class SeriesRequest(BaseModel):
    title: str = Field(min_length=1, max_length=100)
    style: str = Field(default="", max_length=videogen_jobs.MAX_PROMPT_CHARS)
    episodes: List[EpisodeIn] = Field(min_length=1, max_length=MAX_EPISODES)
    # Which episodes to make (1-based numbers). Empty = all of them.
    only: List[int] = Field(default_factory=list)
    engine: str = videogen.DEFAULT_ENGINE
    quality: str = "standard"
    continuity: bool = True            # scene -> scene inside an episode
    episode_continuity: bool = True    # episode -> episode (first scene starts from the last frame)
    badge: bool = True                 # burn "PART n/N" into the video
    badge_template: str = Field(default="PARTIE {n}/{total}", max_length=40)
    music: Optional[str] = None
    music_volume: float = Field(default=0.4, ge=0.0, le=1.0)
    negative_prompt: str = Field(default=videogen.DEFAULT_NEGATIVE_PROMPT, max_length=videogen_jobs.MAX_PROMPT_CHARS)
    seed: Optional[int] = Field(default=None, ge=0, le=2**31 - 100000)
    photo_rights: bool = False


# ------------------------------------------------------------------ script writing


class ScriptError(RuntimeError):
    pass


def llm_model() -> Optional[str]:
    """The local model used to write scripts: ``CLIPFORGE_SERIES_LLM`` or the largest installed one
    (creative writing benefits from size; the model is unloaded right after, freeing the GPU)."""
    forced = os.environ.get("CLIPFORGE_SERIES_LLM", "").strip()
    if forced and forced.lower() != "auto":
        return forced
    try:
        import requests

        resp = requests.get(f"{_OLLAMA_URL}/api/tags", timeout=2)
        resp.raise_for_status()
        models = [m for m in resp.json().get("models", []) if "embed" not in m.get("name", "").lower()]
        return max(models, key=lambda m: m.get("size", 0))["name"] if models else None
    except Exception:  # noqa: BLE001 - no Ollama running
        return None


_SYSTEM = """You are the showrunner of viral vertical mini-series for TikTok. You write the script that a text-to-video model will film, scene by scene.

HOW A VIRAL MINI-SERIES WORKS
- Every episode opens with a HOOK in its first scene: a striking image or a question that makes people stay within two seconds. Never open with establishing shots or slow introductions.
- Stakes escalate from episode to episode. Each episode reveals one thing and raises one new question.
- Every episode except the last ends on a CLIFFHANGER (a reveal, a threat, a decision) so viewers wait for the next part. The last episode pays off the story with a twist, and its final image should make people want to rewatch.
- Short punchy beats, concrete actions, strong emotions, a clear protagonist with a goal.

HOW TO WRITE EACH SCENE PROMPT
- One paragraph in English, present tense, 60 to 120 words: subject and what they DO, the place, the lighting, the camera (angle and movement), the mood, and the sounds you should hear (ambience, effects).
- If characters speak, write the line in quotes inside the prompt, in the requested dialogue language, with who says it and how. Keep dialogue to one or two short lines per scene.
- The "style" field describes the look of the whole series AND the exact appearance of every recurring character (age, face, hair, clothes, build) and recurring place. It is automatically added before every scene, so in scenes refer to characters by name and do not repeat their description.
- No on-screen text, subtitles, logos or captions inside the picture (video models draw text badly). Vertical 9:16 framing. Each scene must be filmable in one continuous shot of the given length.

OUTPUT: only JSON, no commentary, exactly:
{"title": "<catchy series title>", "style": "<look + characters + places>", "episodes": [{"title": "<episode title>", "scenes": [{"prompt": "<scene prompt>", "seconds": <number>}]}]}"""


def _build_user_message(req: ScriptRequest, max_seconds: float) -> str:
    genre = GENRES[req.genre][1] if req.genre in GENRES else req.genre
    seconds = min(req.scene_seconds, max_seconds)
    msg = (
        f"Write a mini-series of exactly {req.episodes} episodes. Each episode has exactly "
        f"{req.scenes_per_episode} scenes of {seconds:g} seconds.\n"
        f"Genre: {genre}.\nDialogue language: {req.dialogue_language}.\n\nPremise:\n{req.premise.strip()}\n"
    )
    if req.notes.strip():
        msg += f"\nExtra instructions:\n{req.notes.strip()}\n"
    return msg


def _extract_json(text: str) -> dict:
    """The first JSON object in a model reply (tolerates code fences and chatter around it)."""
    text = re.sub(r"^```(?:json)?|```$", "", (text or "").strip(), flags=re.MULTILINE).strip()
    start = text.find("{")
    if start < 0:
        raise ValueError("no JSON object in the reply")
    depth, in_str, esc = 0, False, False
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        elif ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return json.loads(text[start:i + 1])
    raise ValueError("unterminated JSON object")


def normalize_script(raw: dict, req: ScriptRequest, max_seconds: float) -> dict:
    """Validate a model's script and fit it to the request (lengths, counts)."""
    episodes = []
    for ep in (raw.get("episodes") or [])[: req.episodes]:
        scenes = []
        for sc in (ep.get("scenes") or [])[: videogen_jobs.MAX_SCENES]:
            prompt = str(sc.get("prompt") or "").strip()
            if len(prompt) < 3:
                continue
            try:
                seconds = float(sc.get("seconds") or req.scene_seconds)
            except (TypeError, ValueError):
                seconds = req.scene_seconds
            scenes.append({"prompt": prompt[: videogen_jobs.MAX_PROMPT_CHARS],
                           "seconds": round(min(max(seconds, 2.0), max_seconds), 1)})
        if scenes:
            episodes.append({"title": str(ep.get("title") or "").strip()[:120], "scenes": scenes})
    if not episodes:
        raise ValueError("the script has no usable episodes")
    return {
        "title": str(raw.get("title") or "").strip()[:100] or "Mini-series",
        "style": str(raw.get("style") or "").strip()[: videogen_jobs.MAX_PROMPT_CHARS],
        "episodes": episodes,
    }


def write_script(req: ScriptRequest) -> dict:
    """Ask the local language model for the whole script. Raises :class:`ScriptError`."""
    import requests

    model = llm_model()
    if not model:
        raise ScriptError(
            "No local language model was found. Install Ollama (ollama.com) and a model "
            "(for example `ollama pull qwen3`), or write the episodes by hand."
        )
    engine = videogen.get_engine(req.engine)
    messages = [
        {"role": "system", "content": _SYSTEM},
        {"role": "user", "content": _build_user_message(req, engine.max_seconds)},
    ]
    last_error = ""
    for attempt in range(2):
        try:
            resp = requests.post(
                f"{_OLLAMA_URL}/api/chat",
                json={
                    "model": model, "stream": False, "think": False, "format": "json",
                    "keep_alive": 0,  # unload at once: the video model needs the whole GPU next
                    "options": {"temperature": 0.9, "num_ctx": 16384, "num_predict": 8000},
                    "messages": messages,
                },
                timeout=SCRIPT_TIMEOUT_S,
            )
            resp.raise_for_status()
            content = resp.json().get("message", {}).get("content", "")
        except Exception as exc:  # noqa: BLE001
            raise ScriptError(f"The local language model ({model}) could not be reached: {exc}") from exc
        try:
            return normalize_script(_extract_json(content), req, engine.max_seconds)
        except (ValueError, TypeError, AttributeError) as exc:
            last_error = str(exc)
            logger.warning("series script attempt %d unusable: %s", attempt + 1, exc)
            messages += [
                {"role": "assistant", "content": content[:6000]},
                {"role": "user", "content": f"That was not usable ({exc}). Reply again with ONLY the JSON object described."},
            ]
    raise ScriptError(f"The language model did not return a usable script ({last_error}). Try again.")


# ------------------------------------------------------------------ generation


def compose_prompt(style: str, scene_prompt: str) -> str:
    style = (style or "").strip()
    scene_prompt = scene_prompt.strip()
    return f"{style}\n\n{scene_prompt}" if style else scene_prompt


def episode_request(
    req: SeriesRequest, index: int, total: int, previous_clip: Optional[dict],
) -> videogen_jobs.VideoGenRequest:
    """The video job for episode ``index`` (0-based)."""
    ep = req.episodes[index]
    n = index + 1
    base_seed = None if req.seed is None else req.seed + 1000 * index
    badge = req.badge_template.format(n=n, total=total) if req.badge and req.badge_template.strip() else None
    return videogen_jobs.VideoGenRequest(
        scenes=[{"prompt": compose_prompt(req.style, s.prompt), "seconds": s.seconds,
                 "image": s.image.model_dump() if s.image else None} for s in ep.scenes],
        photo_rights=req.photo_rights,
        engine=req.engine, quality=req.quality, seed=base_seed, continuity=req.continuity, upscale=True,
        negative_prompt=req.negative_prompt, music=req.music or None, music_volume=req.music_volume,
        title=(f"{req.title} - {ep.title}" if ep.title.strip() else f"{req.title} - {n}")[:120],
        badge=badge,
        start_from_clip=({"clip_id": previous_clip["clip_id"], "index": 0} if previous_clip else None),
        series={"title": req.title[:120], "episode": n, "total": total},
    )


class SeriesRun:
    """One "make these episodes" request; runs them one after the other on the GPU."""

    def __init__(self, req: SeriesRequest) -> None:
        self.id = uuid.uuid4().hex
        self.req = req
        self.created = time.time()
        total = len(req.episodes)
        wanted = sorted({n for n in req.only if 1 <= n <= total}) or list(range(1, total + 1))
        self.total = total
        self.items: List[dict] = [
            {"episode": n, "title": req.episodes[n - 1].title, "status": "queued", "job_id": None,
             "progress": 0.0, "message": "", "clip": None, "error": ""}
            for n in wanted
        ]
        self.cancelled = False
        self.current_job: Optional[videogen_jobs.VideoGenJob] = None
        self._lock = threading.Lock()
        self._previous_clip: Optional[dict] = None

    def _set(self, i: int, **fields) -> None:
        with self._lock:
            self.items[i].update(fields)

    def cancel(self) -> None:
        self.cancelled = True
        job = self.current_job
        if job is not None:
            job.cancel()
        with self._lock:
            for item in self.items:
                if item["status"] == "queued":
                    item["status"], item["message"] = "cancelled", "Cancelled before it started."

    def snapshot(self) -> dict:
        with self._lock:
            items = [dict(i) for i in self.items]
        job = self.current_job
        if job is not None:
            snap = job.snapshot()
            for item in items:
                if item["job_id"] == snap["id"] and item["status"] == "generating":
                    item["progress"] = snap["progress"]
                    item["message"] = snap["message"]
                    item["eta_seconds"] = snap.get("eta_seconds")
                    item["scene"], item["scene_count"] = snap["scene"], snap["scene_count"]
                    if snap.get("download"):
                        item["download"] = snap["download"]
        finished = all(i["status"] in ("done", "failed", "cancelled") for i in items)
        return {"id": self.id, "title": self.req.title, "status": "done" if finished else "running",
                "total": self.total, "items": items}


_RUNS: Dict[str, SeriesRun] = {}
_LOCK = threading.Lock()
_KEEP_MAX = 10
POLL_S = 2.0


def get_run(run_id: str) -> Optional[SeriesRun]:
    with _LOCK:
        return _RUNS.get(run_id)


def start_run(req: SeriesRequest) -> SeriesRun:
    if not videogen.is_installed():
        raise RuntimeError("The video generator is not installed yet.")
    if req.engine not in videogen.ENGINES:
        raise ValueError(f"Unknown video engine '{req.engine}'.")
    engine = videogen.ENGINES[req.engine]
    if any(sc.image for ep in req.episodes for sc in ep.scenes):
        if not req.photo_rights:
            raise ValueError("Confirm that you have the right to use the photo(s): they are yours, or the people shown agreed.")
        if not engine.start_image:
            raise ValueError(f"{engine.label} cannot start a scene from a photo.")
    for n, ep in enumerate(req.episodes, 1):
        for sc in ep.scenes:
            if sc.seconds > engine.max_seconds:
                raise ValueError(f"Episode {n}: {engine.label} makes scenes of at most {engine.max_seconds:g} s.")
    with _LOCK:
        if any(r.snapshot()["status"] == "running" for r in _RUNS.values()):
            raise videogen_jobs.Busy("A series is already being generated.")
        run = SeriesRun(req)
        if len(_RUNS) >= _KEEP_MAX:
            _RUNS.pop(min(_RUNS, key=lambda k: _RUNS[k].created), None)
        _RUNS[run.id] = run
    threading.Thread(target=_run, args=(run,), daemon=True, name="series").start()
    return run


def _run(run: SeriesRun) -> None:
    req = run.req
    engine = videogen.ENGINES[req.engine]
    for i, item in enumerate(run.items):
        if run.cancelled:
            return
        n = item["episode"]
        # Continue from the previous episode's last frame only when that episode is the one just made.
        prev = run._previous_clip if (req.episode_continuity and engine.start_image) else None
        try:
            job_req = episode_request(req, n - 1, run.total, prev)
            run._set(i, status="generating", message="Waiting for the GPU...")
            job = None
            while job is None:
                if run.cancelled:
                    return
                try:
                    job = videogen_jobs.start_job(job_req)
                except videogen_jobs.Busy:
                    time.sleep(POLL_S)
            run.current_job = job
            run._set(i, job_id=job.id)
            while job.status not in videogen_jobs.TERMINAL:
                time.sleep(POLL_S)
            snap = job.snapshot()
            run.current_job = None
            if snap["status"] == "done":
                run._previous_clip = snap["clip"]
                run._set(i, status="done", progress=1.0, clip=snap["clip"], message="Done.")
            elif snap["status"] == "cancelled":
                run._set(i, status="cancelled", message="Cancelled.")
            else:
                run._previous_clip = None  # the next episode cannot continue from a missing one
                run._set(i, status="failed", error=snap["error"], message="Failed.")
        except Exception as exc:  # noqa: BLE001 - one bad episode must not stop the series
            logger.exception("[%s] episode %s failed to start", run.id, n)
            run.current_job = None
            run._previous_clip = None
            run._set(i, status="failed", error=str(exc), message="Failed.")
