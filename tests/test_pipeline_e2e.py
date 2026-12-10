"""Full pipeline with REAL ffmpeg rendering (only download + Whisper are stubbed)."""

import re
import shutil
import subprocess
import threading
import time

import pytest

from app import history, jobs, pretranscribe
from app.ffmpeg_bin import ffmpeg_exe
from app.models import GenerateRequest
from app.paths import CLIPS_DIR
from tests.helpers import HOOK_MONEY, make_transcript


def _probe(path):
    """(width, height, seconds, has_audio) parsed from `ffmpeg -i`."""
    err = subprocess.run([ffmpeg_exe(), "-i", str(path)], capture_output=True, text=True).stderr
    video_line = next(l for l in err.splitlines() if "Video:" in l)
    w, h = map(int, re.search(r"(\d{3,4})x(\d{3,4})", video_line).groups())
    hh, mm, ss = re.search(r"Duration: (\d+):(\d+):([\d.]+)", err).groups()
    return w, h, int(hh) * 3600 + int(mm) * 60 + float(ss), "Audio:" in err


@pytest.fixture
def stubbed_sources(monkeypatch, sample_video):
    transcript = make_transcript(HOOK_MONEY[:6])  # ~29 s of speech, video is 32 s
    monkeypatch.setattr(jobs.uploads, "resolve_upload", lambda _id: sample_video)
    monkeypatch.setattr(jobs.pretranscribe, "cached", lambda *a, **k: transcript)
    monkeypatch.setattr(
        jobs.pretranscribe, "get_or_transcribe", lambda *a, **k: transcript
    )
    created = []
    yield created
    for clip_id in created:
        for index in range(20):
            history.remove_clip(clip_id, index)
        shutil.rmtree(CLIPS_DIR / clip_id, ignore_errors=True)


def _run(req, created):
    job = jobs.create_job(req)
    jobs._run_pipeline(job)
    if job.clip_id:
        created.append(job.clip_id)
    return job


def test_crop_mode_renders_vertical_clips_with_audio(stubbed_sources):
    req = GenerateRequest(upload_id="x", num_clips=2, clip_length=10, caption_style="bold_white")
    job = _run(req, stubbed_sources)

    assert job.status == "done", job.error
    clips = job.snapshot()["clips"]
    assert len(clips) == 2
    for clip in clips:
        assert clip["title"] and clip["score"] is not None and clip["reason"]
        w, h, seconds, has_audio = _probe(CLIPS_DIR / job.clip_id / f"{clip['index']}.mp4")
        assert (w, h) == (1080, 1920)
        assert seconds == pytest.approx(10.0, abs=0.3)
        assert has_audio


def test_square_mode_renders_with_the_rounded_mask(stubbed_sources):
    req = GenerateRequest(upload_id="x", num_clips=1, clip_length=8, fit_mode="square")
    job = _run(req, stubbed_sources)

    assert job.status == "done", job.error
    w, h, seconds, has_audio = _probe(CLIPS_DIR / job.clip_id / "0.mp4")
    assert (w, h) == (1080, 1920)
    assert seconds == pytest.approx(8.0, abs=0.3)
    assert has_audio


def test_cancelling_mid_render_stops_the_job_and_leaves_no_half_written_clip(stubbed_sources):
    req = GenerateRequest(upload_id="x", num_clips=2, clip_length=10)
    job = jobs.create_job(req)
    worker = threading.Thread(target=jobs._run_pipeline, args=(job,), daemon=True)
    worker.start()

    deadline = time.monotonic() + 60
    while job.status != "running" or job.stage != "rendering":
        assert time.monotonic() < deadline, "job never reached the render stage"
        time.sleep(0.05)
    job.cancel()
    worker.join(timeout=30)
    if job.clip_id:
        stubbed_sources.append(job.clip_id)

    assert not worker.is_alive(), "pipeline thread must stop after cancel"
    assert job.status == "cancelled"
    assert job.snapshot()["clips"] == [] or len(job.snapshot()["clips"]) < 2


# --------------------------------------------------------------------------- #
# Parallel rendering, failure handling, auto reframe wiring
# --------------------------------------------------------------------------- #
def test_clips_render_in_parallel_but_reach_the_ui_in_order(stubbed_sources, monkeypatch):
    monkeypatch.setenv("CLIPFORGE_RENDER_WORKERS", "3")
    lock = threading.Lock()
    active = {"now": 0, "max": 0}
    real = jobs.generate_clip

    def slow(*args, **kwargs):
        with lock:
            active["now"] += 1
            active["max"] = max(active["max"], active["now"])
        try:
            time.sleep(0.5)
            return real(*args, **kwargs)
        finally:
            with lock:
                active["now"] -= 1

    monkeypatch.setattr(jobs, "generate_clip", slow)
    job = _run(GenerateRequest(upload_id="x", num_clips=3, clip_length=8), stubbed_sources)

    assert job.status == "done", job.error
    assert active["max"] >= 2, "renders should overlap"
    assert [c["index"] for c in job.snapshot()["clips"]] == [0, 1, 2]


def test_a_failed_clip_fails_the_job_and_queued_clips_never_start(stubbed_sources, monkeypatch):
    from app.models import ClipGenerationError

    monkeypatch.setenv("CLIPFORGE_RENDER_WORKERS", "1")
    real = jobs.generate_clip
    started = []

    def flaky(source, start, end, opts, cancel=None):
        started.append(opts.index)
        if opts.index == 1:
            raise ClipGenerationError("boom")
        return real(source, start, end, opts, cancel=cancel)

    monkeypatch.setattr(jobs, "generate_clip", flaky)
    job = _run(GenerateRequest(upload_id="x", num_clips=3, clip_length=8), stubbed_sources)

    assert job.status == "error" and "boom" in job.error
    assert started == [0, 1], "the third clip must not start after a failure"


def test_auto_reframe_keyframes_reach_the_render(stubbed_sources, monkeypatch):
    calls = []
    keyframes = [{"time": 0.0, "pos_x": 20.0, "pos_y": 50.0, "zoom": 100.0},
                 {"time": 6.0, "pos_x": 80.0, "pos_y": 50.0, "zoom": 100.0}]
    monkeypatch.setattr(jobs.autoreframe, "probe_size", lambda p: (1280, 720))
    monkeypatch.setattr(jobs.autoreframe, "auto_reframe_keyframes",
                        lambda src, start, end, aspect, size=None: calls.append(aspect) or keyframes)
    job = _run(GenerateRequest(upload_id="x", num_clips=1, clip_length=8), stubbed_sources)

    assert job.status == "done", job.error
    clip = job.snapshot()["clips"][0]
    assert clip["auto_reframed"] is True and calls == [pytest.approx(9 / 16)]
    w, h, seconds, _ = _probe(CLIPS_DIR / job.clip_id / "0.mp4")
    assert (w, h) == (1080, 1920) and seconds == pytest.approx(8.0, abs=0.3)


def test_auto_reframe_can_be_switched_off(stubbed_sources, monkeypatch):
    monkeypatch.setattr(jobs.autoreframe, "auto_reframe_keyframes",
                        lambda *a, **k: pytest.fail("auto reframe should be off"))
    job = _run(GenerateRequest(upload_id="x", num_clips=1, clip_length=8, auto_reframe=False), stubbed_sources)
    assert job.status == "done", job.error
    assert job.snapshot()["clips"][0]["auto_reframed"] is False


def test_square_mode_uses_a_square_crop_window_for_reframing(stubbed_sources, monkeypatch):
    seen = []
    monkeypatch.setattr(jobs.autoreframe, "probe_size", lambda p: (1280, 720))
    monkeypatch.setattr(jobs.autoreframe, "auto_reframe_keyframes",
                        lambda src, start, end, aspect, size=None: seen.append(aspect))
    job = _run(GenerateRequest(upload_id="x", num_clips=1, clip_length=8, fit_mode="square"), stubbed_sources)
    assert job.status == "done", job.error
    assert seen == [1.0]


# --------------------------------------------------------------------------- #
# Sponsor / promotion skipping
# --------------------------------------------------------------------------- #
AD = ["This video is sponsored by Nordvpn.", "Use code Alex for 30% off, the link is in the description.", "Anyway, back to the video."]


def _with_ad(monkeypatch):
    """A ~30 s transcript with an ad read in the middle (video file is 32 s)."""
    from tests.helpers import make_transcript

    transcript = make_transcript(HOOK_MONEY[:2] + AD + HOOK_MONEY[2:4])
    monkeypatch.setattr(jobs.pretranscribe, "cached", lambda *a, **k: transcript)
    monkeypatch.setattr(jobs.pretranscribe, "get_or_transcribe", lambda *a, **k: transcript)
    first = next(s for s in transcript["segments"] if s["text"] == AD[0])
    last = next(s for s in transcript["segments"] if s["text"] == AD[-1])
    return first["start"], last["end"]


def test_clips_never_contain_a_sponsor_read_and_the_ui_is_told(stubbed_sources, monkeypatch):
    ad_start, ad_end = _with_ad(monkeypatch)
    job = _run(GenerateRequest(upload_id="x", num_clips=3, clip_length=6), stubbed_sources)

    assert job.status == "done", job.error
    snap = job.snapshot()
    assert len(snap["commercial"]) == 1 and snap["commercial"][0]["kind"] == "sponsor"
    assert snap["clips"], "the clean parts still make clips"
    for clip in snap["clips"]:
        assert min(clip["end"], ad_end) - max(clip["start"], ad_start) <= 1.0, clip


def test_the_switch_turns_sponsor_skipping_off(stubbed_sources, monkeypatch):
    _with_ad(monkeypatch)
    job = _run(GenerateRequest(upload_id="x", num_clips=3, clip_length=6, skip_sponsors=False), stubbed_sources)
    assert job.status == "done", job.error
    assert job.snapshot()["commercial"] == []


def test_a_video_that_is_all_advertising_fails_with_a_clear_message(stubbed_sources, monkeypatch):
    from tests.helpers import make_transcript

    transcript = make_transcript(AD * 4)
    monkeypatch.setattr(jobs.pretranscribe, "cached", lambda *a, **k: transcript)
    monkeypatch.setattr(jobs.pretranscribe, "get_or_transcribe", lambda *a, **k: transcript)
    job = _run(GenerateRequest(upload_id="x", num_clips=2, clip_length=6), stubbed_sources)
    assert job.status == "error" and "sponsored or promotional" in job.error


def test_a_crash_in_detection_never_fails_the_job(stubbed_sources, monkeypatch):
    def broken(_transcript):
        raise RuntimeError("detector bug")

    monkeypatch.setattr(jobs.commercial, "detect", broken)
    job = _run(GenerateRequest(upload_id="x", num_clips=1, clip_length=8), stubbed_sources)
    assert job.status == "done", job.error
    assert job.snapshot()["commercial"] == []
