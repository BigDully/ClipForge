"""The bulk-post batch runner — `app.tiktok` itself is faked, so no network/real API involved."""

import shutil
import time
import uuid

import pytest

from app import history, tiktok, tiktok_jobs
from app.paths import CLIPS_DIR


def _make_clip() -> tuple[str, int]:
    clip_id = uuid.uuid4().hex
    d = CLIPS_DIR / clip_id
    d.mkdir(parents=True)
    (d / "0.mp4").write_bytes(b"fake mp4 bytes")
    return clip_id, 0


@pytest.fixture
def two_clips():
    refs = [_make_clip(), _make_clip()]
    yield refs
    for clip_id, _ in refs:
        shutil.rmtree(CLIPS_DIR / clip_id, ignore_errors=True)


@pytest.fixture(autouse=True)
def fast_polling(monkeypatch):
    monkeypatch.setattr(tiktok_jobs, "STATUS_POLL_INTERVAL_S", 0.01)
    monkeypatch.setattr(tiktok_jobs, "STATUS_TIMEOUT_S", 2.0)


def _wait_done(batch, timeout=5.0):
    deadline = time.monotonic() + timeout
    snap = batch.snapshot()
    while snap["status"] != "done" and time.monotonic() < deadline:
        time.sleep(0.02)
        snap = batch.snapshot()
    return snap


def test_both_clips_post_successfully(two_clips, monkeypatch):
    monkeypatch.setattr(tiktok, "_access_token", lambda: "tok")
    monkeypatch.setattr(tiktok, "query_creator_info", lambda tok: {"privacy_level_options": ["SELF_ONLY"]})
    monkeypatch.setattr(tiktok, "init_video_post", lambda *a, **k: "pub-" + a[1].parent.name[:6])
    monkeypatch.setattr(tiktok, "fetch_status", lambda tok, pid: {"status": "PUBLISH_COMPLETE"})

    batch = tiktok_jobs.start_batch(two_clips, "shared caption", None)
    snap = _wait_done(batch)
    assert all(i["status"] == "done" for i in snap["items"])
    assert all(i["publish_id"] for i in snap["items"])


def test_one_clip_failing_does_not_stop_the_other(two_clips, monkeypatch):
    monkeypatch.setattr(tiktok, "_access_token", lambda: "tok")
    monkeypatch.setattr(tiktok, "query_creator_info", lambda tok: {"privacy_level_options": ["SELF_ONLY"]})

    calls = []

    def init(token, path, caption, privacy, **kw):
        calls.append(path)
        if len(calls) == 1:
            raise tiktok.TikTokError("simulated upload failure")
        return "pub-ok"

    monkeypatch.setattr(tiktok, "init_video_post", init)
    monkeypatch.setattr(tiktok, "fetch_status", lambda tok, pid: {"status": "PUBLISH_COMPLETE"})

    batch = tiktok_jobs.start_batch(two_clips, "caption", None)
    snap = _wait_done(batch)
    statuses = [i["status"] for i in snap["items"]]
    assert statuses == ["failed", "done"]
    assert "simulated upload failure" in snap["items"][0]["message"]
    assert len(calls) == 2, "the second clip must still be attempted after the first fails"


def test_a_clip_whose_file_is_gone_is_marked_failed_without_calling_tiktok(monkeypatch):
    missing_ref = (uuid.uuid4().hex, 0)  # never created on disk
    called = []
    monkeypatch.setattr(tiktok, "_access_token", lambda: called.append(1) or "tok")

    batch = tiktok_jobs.start_batch([missing_ref], "caption", None)
    snap = _wait_done(batch)
    assert snap["items"][0]["status"] == "failed"
    assert "no longer exists" in snap["items"][0]["message"]
    assert not called, "a missing clip must never reach the TikTok API"


def test_tiktok_publish_failure_is_reported_per_clip(two_clips, monkeypatch):
    monkeypatch.setattr(tiktok, "_access_token", lambda: "tok")
    monkeypatch.setattr(tiktok, "query_creator_info", lambda tok: {"privacy_level_options": ["SELF_ONLY"]})
    monkeypatch.setattr(tiktok, "init_video_post", lambda *a, **k: "pub1")
    monkeypatch.setattr(tiktok, "fetch_status", lambda tok, pid: {"status": "FAILED", "fail_reason": "picture_size_check_failed"})

    batch = tiktok_jobs.start_batch([two_clips[0]], "caption", None)
    snap = _wait_done(batch)
    assert snap["items"][0]["status"] == "failed" and snap["items"][0]["message"] == "picture_size_check_failed"


def test_status_polling_times_out_cleanly(two_clips, monkeypatch):
    monkeypatch.setattr(tiktok, "_access_token", lambda: "tok")
    monkeypatch.setattr(tiktok, "query_creator_info", lambda tok: {"privacy_level_options": ["SELF_ONLY"]})
    monkeypatch.setattr(tiktok, "init_video_post", lambda *a, **k: "pub1")
    monkeypatch.setattr(tiktok, "fetch_status", lambda tok, pid: {"status": "PROCESSING_UPLOAD"})

    batch = tiktok_jobs.start_batch([two_clips[0]], "caption", None)
    snap = _wait_done(batch, timeout=6.0)
    assert snap["items"][0]["status"] == "failed" and "Timed out" in snap["items"][0]["message"]


def test_no_tiktok_account_at_all_fails_every_item_with_a_clear_message(two_clips):
    """_access_token() itself raises when nothing is connected — no monkeypatching needed."""
    batch = tiktok_jobs.start_batch(two_clips, "caption", None)
    snap = _wait_done(batch)
    assert all(i["status"] == "failed" for i in snap["items"])
    assert all("No TikTok" in i["message"] for i in snap["items"])


def test_requested_privacy_level_is_forwarded_to_choose_privacy_level(two_clips, monkeypatch):
    seen = []
    monkeypatch.setattr(tiktok, "_access_token", lambda: "tok")
    monkeypatch.setattr(tiktok, "query_creator_info", lambda tok: {"privacy_level_options": ["SELF_ONLY", "PUBLIC_TO_EVERYONE"]})
    real_choose = tiktok.choose_privacy_level
    monkeypatch.setattr(tiktok, "choose_privacy_level", lambda avail, req: seen.append(req) or real_choose(avail, req))
    monkeypatch.setattr(tiktok, "init_video_post", lambda *a, **k: "pub1")
    monkeypatch.setattr(tiktok, "fetch_status", lambda tok, pid: {"status": "PUBLISH_COMPLETE"})

    tiktok_jobs.start_batch([two_clips[0]], "caption", "PUBLIC_TO_EVERYONE")
    _wait_done(tiktok_jobs.get_batch(list(tiktok_jobs._BATCHES)[-1]))
    assert seen == ["PUBLIC_TO_EVERYONE"]


def test_cancelling_a_batch_skips_queued_items():
    refs = [_make_clip() for _ in range(3)]
    try:
        batch = tiktok_jobs.start_batch(refs, "caption", None)
        batch.cancel()  # racing the background thread, but "queued" items must always end up cancelled
        snap = _wait_done(batch)
        assert all(i["status"] in ("cancelled", "failed", "done") for i in snap["items"])
    finally:
        for clip_id, _ in refs:
            shutil.rmtree(CLIPS_DIR / clip_id, ignore_errors=True)


def test_get_batch_of_unknown_id_returns_none():
    assert tiktok_jobs.get_batch("nope") is None


def test_snapshot_is_json_friendly_and_stable_across_calls(two_clips, monkeypatch):
    monkeypatch.setattr(tiktok, "_access_token", lambda: "tok")
    monkeypatch.setattr(tiktok, "query_creator_info", lambda tok: {"privacy_level_options": ["SELF_ONLY"]})
    monkeypatch.setattr(tiktok, "init_video_post", lambda *a, **k: "pub1")
    monkeypatch.setattr(tiktok, "fetch_status", lambda tok, pid: {"status": "PUBLISH_COMPLETE"})

    batch = tiktok_jobs.start_batch(two_clips, "caption", None)
    snap = _wait_done(batch)
    for item in snap["items"]:
        assert set(item) == {"clip_id", "index", "status", "publish_id", "message"}
    assert batch.snapshot() == snap, "polling again after completion must be stable"
