"""Bulk-post a batch of clips to TikTok with one shared caption.

Each clip is posted independently (one failing - a deleted file, a transient
TikTok error - never stops the others), and progress is polled the same way as
every other background task in this app (see ``prefetch.py`` / ``jobs.py``):
``start_batch`` returns a ``PostBatch`` id immediately, the frontend polls
``get_batch(id).snapshot()`` for live per-clip status.
"""

from __future__ import annotations

import logging
import threading
import time
import uuid
from typing import Dict, List, Optional, Sequence, Tuple

from . import history, tiktok
from .paths import CLIPS_DIR

logger = logging.getLogger("ai_video_clipper.tiktok_jobs")

# How long we keep polling one clip's publish status before giving up (TikTok
# usually finishes processing a short clip in well under a minute).
STATUS_TIMEOUT_S = 180.0
STATUS_POLL_INTERVAL_S = 3.0
TERMINAL_TIKTOK_STATUSES = {"PUBLISH_COMPLETE", "FAILED"}


class PostBatch:
    """One "post these clips" request; thread-safe, in-memory (like Job/Prefetch)."""

    def __init__(self, refs: Sequence[Tuple[str, int]], caption: str, privacy_level: Optional[str],
                 captions: Optional[Sequence[str]] = None) -> None:
        self.id = uuid.uuid4().hex
        self.created = time.time()
        self.caption = caption
        self.privacy_level = privacy_level
        self.items: List[dict] = [
            {"clip_id": clip_id, "index": index, "status": "queued", "publish_id": None, "message": ""}
            for clip_id, index in refs
        ]
        # One caption per clip (a mini-series numbers its parts); kept out of the public snapshot.
        self.captions: List[str] = list(captions) if captions is not None else [caption] * len(refs)
        self.cancelled = False
        self._lock = threading.Lock()
        self._rev = 0

    def _update(self, i: int, **fields) -> None:
        with self._lock:
            self.items[i].update(fields)
            self._rev += 1

    def cancel(self) -> None:
        with self._lock:
            self.cancelled = True
            for item in self.items:
                if item["status"] == "queued":
                    item["status"], item["message"] = "cancelled", "Cancelled before it started."
            self._rev += 1

    def snapshot(self) -> dict:
        with self._lock:
            items = [dict(i) for i in self.items]
            rev = self._rev
        done = all(i["status"] in ("done", "failed", "cancelled") for i in items)
        return {
            "id": self.id,
            "status": "done" if done else "running",
            "items": items,
            "rev": rev,
        }


_BATCHES: Dict[str, PostBatch] = {}
_LOCK = threading.Lock()
_KEEP_MAX = 30


def get_batch(batch_id: str) -> Optional[PostBatch]:
    with _LOCK:
        return _BATCHES.get(batch_id)


def start_batch(refs: Sequence[Tuple[str, int]], caption: str, privacy_level: Optional[str],
                captions: Optional[Sequence[str]] = None) -> PostBatch:
    batch = PostBatch(refs, caption, privacy_level, captions)
    with _LOCK:
        if len(_BATCHES) >= _KEEP_MAX:
            oldest = min(_BATCHES, key=lambda k: _BATCHES[k].created)
            _BATCHES.pop(oldest, None)
        _BATCHES[batch.id] = batch
    threading.Thread(target=_run_batch, args=(batch,), daemon=True).start()
    return batch


def _run_batch(batch: PostBatch) -> None:
    for i, item in enumerate(batch.items):
        if batch.cancelled:
            return
        clip_path = history.clip_path(item["clip_id"], item["index"])
        if clip_path is None or not clip_path.exists():
            batch._update(i, status="failed", message="This clip's file no longer exists on disk.")
            continue
        try:
            _post_one(batch, i, clip_path)
        except tiktok.TikTokError as exc:
            batch._update(i, status="failed", message=str(exc))
        except Exception as exc:  # noqa: BLE001 - never let the thread die silently
            logger.exception("[%s] unexpected error posting clip %s/%s", batch.id, item["clip_id"], item["index"])
            batch._update(i, status="failed", message=f"Unexpected error: {exc}")


def _post_one(batch: PostBatch, i: int, clip_path) -> None:
    batch._update(i, status="uploading", message="Checking your TikTok account...")
    access_token = tiktok._access_token()
    info = tiktok.query_creator_info(access_token)
    privacy = tiktok.choose_privacy_level(info.get("privacy_level_options") or [], batch.privacy_level)

    batch._update(i, status="uploading", message="Uploading to TikTok...")
    publish_id = tiktok.init_video_post(
        access_token, clip_path, batch.captions[i], privacy,
        disable_duet=bool(info.get("duet_disabled")),
        disable_comment=bool(info.get("comment_disabled")),
        disable_stitch=bool(info.get("stitch_disabled")),
        # Videos made by the built-in generator are labelled as AI-generated on TikTok.
        is_aigc=history.is_generated(batch.items[i]["clip_id"]),
    )
    batch._update(i, status="processing", publish_id=publish_id, message="TikTok is processing the upload...")

    deadline = time.monotonic() + STATUS_TIMEOUT_S
    while time.monotonic() < deadline:
        if batch.cancelled:
            return
        status = tiktok.fetch_status(access_token, publish_id)
        state = status.get("status")
        if state == "PUBLISH_COMPLETE":
            batch._update(i, status="done", message="Posted" + (" (private — pending TikTok review)" if privacy == "SELF_ONLY" else "."))
            return
        if state == "FAILED":
            batch._update(i, status="failed", message=status.get("fail_reason") or "TikTok reported the post failed.")
            return
        batch._update(i, message=f"TikTok is processing the upload... ({state or 'working'})")
        time.sleep(STATUS_POLL_INTERVAL_S)
    batch._update(i, status="failed", message="Timed out waiting for TikTok to finish processing the post.")
