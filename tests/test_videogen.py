"""AI video generator: install order, request limits, worker protocol, final assembly, API.

The real model (a 34 GB download that needs the GPU) is never loaded here: a tiny fake worker
speaks the same stdout protocol and produces real mp4 scenes with ffmpeg, so everything around
the model - job state, progress, cancellation, joining scenes, music, history - runs for real.
"""

import json
import subprocess
import sys
import textwrap
import time

import pytest
from pydantic import ValidationError

from app import history, videogen, videogen_jobs
from app.ffmpeg_bin import ffmpeg_exe

FAKE_WORKER = textwrap.dedent(
    '''
    import json, os, subprocess, sys, time
    def emit(**f): print("CFGEN " + json.dumps(f), flush=True)
    spec = json.load(open(sys.argv[1], encoding="utf-8"))
    mode = os.environ.get("FAKE_MODE", "ok")
    emit(event="loading", message="Loading the model...")
    if mode == "fail" or any("EXPLODE" in sc["prompt"] for sc in spec["scenes"]):
        emit(event="error", message="The GPU ran out of memory.")
        sys.exit(1)
    steps = spec["steps"]
    if os.environ.get("FAKE_SPEC_DUMP"):
        open(os.environ["FAKE_SPEC_DUMP"], "w").write(json.dumps(spec))
    for i, scene in enumerate(spec["scenes"]):
        emit(event="scene_start", scene=i)
        for s in range(steps):
            emit(event="step", scene=i, step=s + 1, steps=steps)
            if mode == "slow":
                time.sleep(0.5)
        path = os.path.join(spec["out_dir"], "scene_%02d.mp4" % i)
        cmd = [spec["ffmpeg"], "-y", "-loglevel", "error", "-f", "lavfi", "-i",
               "testsrc=size=%dx%d:rate=%d" % (spec["width"], spec["height"], spec["fps"])]
        if spec.get("engine_kind") == "ltx":
            cmd += ["-f", "lavfi", "-i", "sine=frequency=220:sample_rate=48000", "-c:a", "aac"]
        cmd += ["-t", "1", "-c:v", "libx264", "-pix_fmt", "yuv420p", path]
        subprocess.run(cmd, check=True)
        emit(event="scene_done", scene=i, file=path)
    emit(event="done")
    '''
)


@pytest.fixture
def gen_env(tmp_path, monkeypatch):
    """Point the generator at a temp dir with a fake worker and pretend it is installed."""
    worker = tmp_path / "fake_worker.py"
    worker.write_text(FAKE_WORKER, encoding="utf-8")
    monkeypatch.setattr(videogen, "WORKER_FILE", worker)
    monkeypatch.setattr(videogen, "gen_python", lambda: sys.executable)
    monkeypatch.setattr(videogen, "is_installed", lambda: True)
    monkeypatch.setattr(videogen, "MARKER_FILE", tmp_path / "installed.json")
    monkeypatch.setattr(videogen_jobs, "GEN_DIR", tmp_path / "gen")
    monkeypatch.setattr(videogen_jobs, "CLIPS_DIR", tmp_path / "clips")
    (tmp_path / "gen").mkdir()
    entries = []
    monkeypatch.setattr(history, "add_entry", lambda **kw: entries.append(kw))
    monkeypatch.setattr(history, "CLIPS_DIR", tmp_path / "clips")   # clip_path() must see the temp clips
    monkeypatch.setattr(videogen_jobs.encoders, "use_hardware", lambda: False)  # deterministic CPU encode
    with videogen_jobs._LOCK:
        videogen_jobs._JOBS.clear()
    return tmp_path, entries


def _wait(job, timeout=60):
    end = time.time() + timeout
    while job.status not in videogen_jobs.TERMINAL and time.time() < end:
        time.sleep(0.1)
    return job.snapshot()


def _probe(path):
    out = subprocess.run(
        [ffmpeg_exe(), "-hide_banner", "-i", str(path)], capture_output=True, text=True
    ).stderr
    return out


# ------------------------------------------------------------------ pure helpers


def test_frame_counts_follow_each_models_grid():
    for seconds in (2, 2.5, 3, 4, 5):
        n = videogen.frames_for(seconds, 24)
        assert (n - 1) % 4 == 0
        assert abs(n / 24 - seconds) < 0.2
    assert videogen.frames_for(5, 24) == 121
    # LTX needs 8k + 1.
    for seconds in (2, 3, 5, 7.5, 10, 20):
        n = videogen.frames_for(seconds, 24, 8)
        assert (n - 1) % 8 == 0 and 0 <= n / 24 - seconds < 0.4
    assert videogen.frames_for(10, 24, 8) == 241


def test_request_limits():
    ok = videogen_jobs.VideoGenRequest(scenes=[{"prompt": "a fox in the snow"}])
    assert ok.scenes[0].seconds == 5.0
    with pytest.raises(ValidationError):
        videogen_jobs.VideoGenRequest(scenes=[])
    with pytest.raises(ValidationError):
        videogen_jobs.VideoGenRequest(scenes=[{"prompt": "x" * 10}] * (videogen_jobs.MAX_SCENES + 1))
    with pytest.raises(ValidationError):
        videogen_jobs.VideoGenRequest(scenes=[{"prompt": "a fox", "seconds": 30}])


def test_prompts_can_be_long():
    long_prompt = "A slow cinematic shot of a fox in the snow, " * 200  # about 9000 characters
    assert len(long_prompt) > 2000
    req = videogen_jobs.VideoGenRequest(scenes=[{"prompt": long_prompt}], negative_prompt="blurry " * 500)
    assert len(req.scenes[0].prompt) == len(long_prompt)
    with pytest.raises(ValidationError):
        videogen_jobs.VideoGenRequest(scenes=[{"prompt": "x" * (videogen_jobs.MAX_PROMPT_CHARS + 1)}])


def test_the_default_negative_prompt_only_targets_image_quality():
    # A quality prompt, not a subject-matter filter; ClipForge adds no content filter of its own.
    words = videogen.DEFAULT_NEGATIVE_PROMPT.lower()
    assert "blurry" in words and "watermark" in words


# ------------------------------------------------------------------ install


def test_install_never_lets_pypi_replace_the_cuda_torch(monkeypatch, tmp_path):
    """Regression: with PyPI visible next to the CUDA index, pip chose torch 2.x+cpu."""
    calls = []
    monkeypatch.setattr(videogen, "GEN_DIR", tmp_path)
    monkeypatch.setattr(videogen, "GEN_LIBS_DIR", tmp_path / "libs")
    monkeypatch.setattr(videogen, "MARKER_FILE", tmp_path / "installed.json")
    monkeypatch.setattr(videogen, "_pip_command", lambda: ["pip"])
    monkeypatch.setattr(videogen, "_run_pip", lambda args, label, no_deps=False: calls.append((list(args), no_deps)))
    monkeypatch.setattr(videogen, "_install_ltx_sources", lambda: calls.append((["ltx-sources"], False)))
    monkeypatch.setattr(videogen, "probe", lambda: {"torch": "2.9.0+cu128", "cuda": True, "diffusers": "0.35", "ltx": True, "gpu": "RTX"})
    videogen._run_install()

    assert videogen.install_snapshot()["state"] == "done", videogen.install_snapshot()
    torch_args, _ = calls[0]
    assert "torch" in torch_args and "--index-url" in torch_args
    assert "--extra-index-url" not in torch_args  # the CUDA index must be the only source of torch
    for args, no_deps in calls[1:]:
        assert "torch" not in args and "torchvision" not in args
        # Anything that could pull torch in again (torchaudio, accelerate) must not resolve dependencies.
        if any(a.startswith(("torchaudio", "accelerate")) for a in args):
            assert no_deps
    assert any(no_deps and "accelerate" in args for args, no_deps in calls)
    assert any(no_deps and any(a.startswith("torchaudio") for a in args) for args, no_deps in calls)
    # transformers is pinned to what the LTX pipelines support.
    assert any("transformers==5.14.1" in args for args, _ in calls)
    assert any(args == ["ltx-sources"] for args, _ in calls)
    assert videogen.read_marker()["version"] == videogen.INSTALL_VERSION
    assert json.loads((tmp_path / "installed.json").read_text())["cuda"] is True


def test_install_fails_loudly_when_torch_cannot_use_the_gpu(monkeypatch, tmp_path):
    monkeypatch.setattr(videogen, "GEN_DIR", tmp_path)
    monkeypatch.setattr(videogen, "GEN_LIBS_DIR", tmp_path / "libs")
    monkeypatch.setattr(videogen, "MARKER_FILE", tmp_path / "installed.json")
    monkeypatch.setattr(videogen, "_pip_command", lambda: ["pip"])
    monkeypatch.setattr(videogen, "_run_pip", lambda *a, **k: None)
    monkeypatch.setattr(videogen, "_install_ltx_sources", lambda: None)
    monkeypatch.setattr(videogen, "probe", lambda: {"torch": "2.9.0+cpu", "cuda": False, "diffusers": "0.35", "ltx": True})
    monkeypatch.setattr(videogen.shutil, "which", lambda name: "nvidia-smi")
    videogen._run_install()
    snap = videogen.install_snapshot()
    assert snap["state"] == "error"
    assert "CUDA" in snap["error"]
    assert not (tmp_path / "installed.json").exists()


# ------------------------------------------------------------------ generation jobs


def test_generation_end_to_end_with_music(gen_env, monkeypatch):
    tmp_path, entries = gen_env
    music_dir = tmp_path / "music"
    music_dir.mkdir()
    subprocess.run([ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "lavfi", "-i", "sine=frequency=330:duration=2",
                    str(music_dir / "beat.mp3")], check=True)
    monkeypatch.setattr(videogen_jobs, "MUSIC_DIR", music_dir)

    req = videogen_jobs.VideoGenRequest(
        scenes=[{"prompt": "a fox in the snow", "seconds": 2}, {"prompt": "the fox looks up", "seconds": 2}],
        engine="wan22-5b", quality="draft", music="beat.mp3", title="Fox story",
    )
    job = videogen_jobs.start_job(req)
    snap = _wait(job)

    assert snap["status"] == "done", snap
    clip = snap["clip"]
    assert clip["title"] == "Fox story" and clip["generated"] is True and clip["filename"] == "ai-Fox-story.mp4"
    out = tmp_path / "clips" / clip["clip_id"] / "0.mp4"
    info = _probe(out)
    assert "1080x1920" in info          # upscaled to TikTok's size
    assert "30 fps" in info
    assert "Audio:" in info              # music mixed in
    assert len(entries) == 1
    assert entries[0]["source_type"] == "generated" and entries[0]["source"] == "a fox in the snow"
    assert entries[0]["settings"]["scenes"] == ["a fox in the snow", "the fox looks up"]
    assert snap["progress"] == 1.0
    # The scratch folder with the intermediate scenes is removed afterwards.
    assert not (tmp_path / "gen" / "work" / job.id).exists()


def test_without_upscale_or_music_the_video_has_no_audio(gen_env):
    tmp_path, _ = gen_env
    job = videogen_jobs.start_job(videogen_jobs.VideoGenRequest(
        scenes=[{"prompt": "a calm lake", "seconds": 2}], engine="wan22-5b", quality="draft", upscale=False))
    snap = _wait(job)
    assert snap["status"] == "done", snap
    info = _probe(tmp_path / "clips" / snap["clip"]["clip_id"] / "0.mp4")
    assert "480x832" in info and "Audio:" not in info


def test_worker_failure_is_reported_with_its_message(gen_env, monkeypatch):
    monkeypatch.setenv("FAKE_MODE", "fail")
    job = videogen_jobs.start_job(videogen_jobs.VideoGenRequest(scenes=[{"prompt": "anything at all"}], engine="wan22-5b", quality="draft"))
    snap = _wait(job)
    assert snap["status"] == "error"
    assert "out of memory" in snap["error"]
    assert snap["clip"] is None


def test_only_one_generation_at_a_time_and_cancel_kills_the_worker(gen_env, monkeypatch):
    monkeypatch.setenv("FAKE_MODE", "slow")
    req = videogen_jobs.VideoGenRequest(scenes=[{"prompt": "a long slow shot"}], engine="wan22-5b", quality="draft")
    job = videogen_jobs.start_job(req)
    with pytest.raises(videogen_jobs.Busy):
        videogen_jobs.start_job(req)

    end = time.time() + 20
    while job.status != "generating" and time.time() < end:
        time.sleep(0.1)
    assert job.status == "generating"
    job.cancel()
    snap = _wait(job, 10)
    assert snap["status"] == "cancelled"
    time.sleep(1.0)
    assert job.snapshot()["status"] == "cancelled"  # a late event must not resurrect it
    assert videogen_jobs.active_job() is None


def test_progress_and_eta_follow_the_steps(gen_env):
    job = videogen_jobs.VideoGenJob(videogen_jobs.VideoGenRequest(
        scenes=[{"prompt": "scene one"}, {"prompt": "scene two"}], engine="wan22-5b", quality="draft"))
    job._gen_started = time.time() - 10
    steps = job.quality.steps
    videogen_jobs._on_step(job, {"scene": 1, "step": steps // 2, "steps": steps})
    snap = job.snapshot()
    assert snap["steps_done"] == steps + steps // 2
    assert 0.05 < snap["progress"] < 0.95
    assert snap["eta_seconds"] is not None and snap["eta_seconds"] > 0


def test_unknown_music_track_is_rejected(gen_env):
    with pytest.raises(ValueError):
        videogen_jobs.start_job(videogen_jobs.VideoGenRequest(scenes=[{"prompt": "a fox"}], music="../../secret.mp3"))


def test_ffmpeg_args_join_scenes_and_loop_music(tmp_path):
    args = videogen_jobs.build_ffmpeg_args(
        ["a.mp4", "b.mp4", "c.mp4"], "out.mp4", upscale=True, music_file="m.mp3", music_volume=0.5,
        duration=15.0, hardware=False)
    graph = args[args.index("-filter_complex") + 1]
    assert "concat=n=3" in graph and "scale=1080:1920" in graph and "crop=1080:1920" in graph
    assert "volume=0.50" in graph and "afade=t=out:st=13.50" in graph
    assert "-stream_loop" in args and args[-1] == "out.mp4"
    with_audio = videogen_jobs.build_ffmpeg_args(
        ["a.mp4", "b.mp4"], "out.mp4", upscale=True, music_file="m.mp3", music_volume=0.5,
        duration=10.0, hardware=False, scene_audio=True)
    graph = with_audio[with_audio.index("-filter_complex") + 1]
    assert "[0:v][0:a][1:v][1:a]concat=n=2:v=1:a=1[cat][sa]" in graph and "amix=inputs=2" in graph
    sound_only = videogen_jobs.build_ffmpeg_args(
        ["a.mp4"], "out.mp4", upscale=False, music_file=None, music_volume=0.5, duration=5.0, hardware=False, scene_audio=True)
    assert "[sa]" in sound_only and "-c:a" in sound_only


def test_ltx_scenes_keep_their_own_sound_and_longer_lengths(gen_env, monkeypatch):
    """LTX: 1080p-class output, scenes longer than 5 s, and the model's audio is kept."""
    tmp_path, entries = gen_env
    dump = tmp_path / "spec.json"
    monkeypatch.setenv("FAKE_SPEC_DUMP", str(dump))
    req = videogen_jobs.VideoGenRequest(
        scenes=[{"prompt": "a ten second shot", "seconds": 10}, {"prompt": "and another", "seconds": 8}],
        engine="ltx23", quality="standard")
    job = videogen_jobs.start_job(req)
    snap = _wait(job)
    assert snap["status"] == "done", snap
    spec = json.loads(dump.read_text())
    assert spec["engine_kind"] == "ltx" and (spec["width"], spec["height"]) == (1088, 1920)
    assert [s["frames"] for s in spec["scenes"]] == [241, 193]      # 10 s and 8 s on the 8k+1 grid
    assert spec["ltx"]["checkpoint"][0] == "Lightricks/LTX-2.3" and spec["quantization"] == "fp8-cast"
    info = _probe(tmp_path / "clips" / snap["clip"]["clip_id"] / "0.mp4")
    assert "1080x1920" in info and "Audio:" in info
    assert entries[0]["settings"]["engine"] == "ltx23" and entries[0]["settings"]["audio"] is True


def test_ltx_music_is_mixed_under_the_model_audio(gen_env, monkeypatch):
    tmp_path, _ = gen_env
    music_dir = tmp_path / "music"
    music_dir.mkdir()
    subprocess.run([ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "lavfi", "-i", "sine=frequency=330:duration=2",
                    str(music_dir / "beat.mp3")], check=True)
    monkeypatch.setattr(videogen_jobs, "MUSIC_DIR", music_dir)
    job = videogen_jobs.start_job(videogen_jobs.VideoGenRequest(
        scenes=[{"prompt": "a quiet street", "seconds": 2}], engine="ltx23", quality="draft", music="beat.mp3"))
    snap = _wait(job)
    assert snap["status"] == "done", snap
    assert "Audio:" in _probe(tmp_path / "clips" / snap["clip"]["clip_id"] / "0.mp4")


def test_each_engine_enforces_its_own_maximum_length(gen_env):
    with pytest.raises(ValueError, match="at most 5"):
        videogen_jobs.start_job(videogen_jobs.VideoGenRequest(scenes=[{"prompt": "too long", "seconds": 8}], engine="wan22-5b"))
    with pytest.raises(ValueError, match="at most 10"):
        videogen_jobs.start_job(videogen_jobs.VideoGenRequest(scenes=[{"prompt": "too long", "seconds": 15}], engine="ltx23"))
    with pytest.raises(ValueError, match="Unknown video engine"):
        videogen_jobs.start_job(videogen_jobs.VideoGenRequest(scenes=[{"prompt": "whatever"}], engine="nope"))


def test_ltx_tick_events_are_counted_per_scene(gen_env):
    job = videogen_jobs.VideoGenJob(videogen_jobs.VideoGenRequest(
        scenes=[{"prompt": "one"}, {"prompt": "two"}], engine="ltx23", quality="draft"))
    job.scene = 2  # second scene running
    job._gen_started = time.time() - 30
    videogen_jobs._on_step(job, {"scene": 1, "step": 5, "steps": job.quality.steps})
    snap = job.snapshot()
    assert snap["steps_done"] == job.quality.steps + 5 and snap["steps_total"] == job.quality.steps * 2


def test_ltx_progress_counts_windows_and_bars(gen_env):
    assert [videogen_jobs._ltx_windows(f, 97, 25) for f in (49, 97, 121, 193, 241)] == [1, 1, 2, 3, 3]
    assert [videogen_jobs._ltx_windows(f, 49, 17) for f in (49, 73, 97, 241)] == [1, 2, 3, 7]
    job = videogen_jobs.VideoGenJob(videogen_jobs.VideoGenRequest(
        scenes=[{"prompt": "ten seconds", "seconds": 10}], engine="ltx23", quality="standard"))
    job.quality = videogen.Quality("t", "t", 1088, 1920, 11, "", window=97, carry=25)
    job.scene, job._scene_frames, job._gen_started = 1, [241], time.time() - 60
    fractions = []
    for ev in ({"n": 4, "total": 8}, {"n": 8, "total": 8}, {"n": 2, "total": 3}, {"n": 3, "total": 3}, {"n": 8, "total": 8}):
        videogen_jobs._on_tick(job, ev)
        fractions.append(job.snapshot()["steps_done"] / job.quality.steps)
    assert fractions == sorted(fractions)                    # never goes backwards
    assert abs(fractions[3] - 2 / 6) < 1 / job.quality.steps  # two of the six bars (3 windows x 2) are finished
    assert fractions[-1] < 1.0


def test_the_worker_retries_a_scene_after_the_intermittent_storage_error():
    from app import videogen_worker as w

    flaky = {"calls": 0}
    retried = []

    def run():
        flaky["calls"] += 1
        if flaky["calls"] < 3:
            raise RuntimeError("Attempted to access the data pointer on an invalid python storage.")

    w.run_with_retries(run, attempts=3, on_retry=lambda n, e: retried.append(n), sleep=lambda s: None)
    assert flaky["calls"] == 3 and retried == [1, 2]

    # Still failing on the last attempt: the error reaches the caller.
    def always():
        raise RuntimeError("invalid python storage")

    with pytest.raises(RuntimeError, match="invalid python storage"):
        w.run_with_retries(always, attempts=2, sleep=lambda s: None)


def test_the_worker_never_retries_what_retrying_cannot_fix():
    from app import videogen_worker as w

    for exc in (ValueError("Resolution is not divisible by 64"), RuntimeError("CUDA error: out of memory"), KeyboardInterrupt()):
        calls = []

        def run(exc=exc):
            calls.append(1)
            raise exc

        with pytest.raises(type(exc)):
            w.run_with_retries(run, attempts=3, sleep=lambda s: None)
        assert calls == [1]


# ------------------------------------------------------------------ TikTok label


def test_generated_clips_are_labelled_ai_on_tiktok(monkeypatch, tmp_path):
    import app.tiktok as tiktok

    sent = {}

    class Resp:
        status_code = 200
        text = "{}"

        def json(self):
            return {"data": {"publish_id": "p1", "upload_url": "http://upload.invalid/x"}, "error": {"code": "ok"}}

    class FakeRequests:
        class RequestException(Exception):
            pass

        @staticmethod
        def post(url, headers=None, json=None, **kw):
            sent["payload"] = json
            return Resp()

        @staticmethod
        def put(*a, **k):
            return Resp()

    video = tmp_path / "v.mp4"
    video.write_bytes(b"x" * 1000)
    monkeypatch.setitem(sys.modules, "requests", FakeRequests)
    monkeypatch.setattr(tiktok._init_limiter, "wait", lambda: None)
    tiktok.init_video_post("tok", video, "hello", "SELF_ONLY", is_aigc=True)
    assert sent["payload"]["post_info"]["is_aigc"] is True
    tiktok.init_video_post("tok", video, "hello", "SELF_ONLY")
    assert "is_aigc" not in sent["payload"]["post_info"]


# ------------------------------------------------------------------ HTTP API


def test_status_endpoint_describes_the_engine(client, monkeypatch, tmp_path):
    monkeypatch.setattr(videogen, "MARKER_FILE", tmp_path / "none.json")
    body = client.get("/api/videogen/status").json()
    assert body["installed"] is False
    assert body["default_engine"] == "ltx23" and body["engine"]["id"] == "ltx23"
    engines = {e["id"]: e for e in body["engines"]}
    assert set(engines) == {"ltx23", "wan22-5b"}
    assert engines["ltx23"]["max_seconds"] == 10 and engines["ltx23"]["has_audio"] is True
    assert {q["id"] for q in engines["ltx23"]["qualities"]} == {"draft", "standard"}
    std = next(q for q in engines["ltx23"]["qualities"] if q["id"] == "standard")
    assert min(std["width"], std["height"]) >= 1080 - 8   # native 1080p-class
    q_std = videogen.ENGINES["ltx23"].qualities["standard"]
    assert (q_std.window - 1) % 8 == 0 and (q_std.carry - 1) % 8 == 0 and q_std.carry < q_std.window  # 8k+1 grid
    for q in engines["ltx23"]["qualities"]:              # the two-stage pipeline needs multiples of 64
        assert q["width"] % 64 == 0 and q["height"] % 64 == 0
    assert engines["wan22-5b"]["max_seconds"] == 5 and engines["wan22-5b"]["has_audio"] is False
    assert body["default_negative_prompt"]


def test_generate_requires_the_install(client, monkeypatch):
    monkeypatch.setattr(videogen, "is_installed", lambda: False)
    r = client.post("/api/videogen/generate", json={"scenes": [{"prompt": "a fox in the snow"}]})
    assert r.status_code == 400 and "not installed" in r.json()["detail"]


def test_generate_validates_scenes(client):
    assert client.post("/api/videogen/generate", json={"scenes": []}).status_code == 422
    assert client.post("/api/videogen/generate", json={"scenes": [{"prompt": "a fox", "seconds": 99}]}).status_code == 422


def test_generate_poll_and_unknown_ids(client, gen_env):
    r = client.post("/api/videogen/generate", json={"scenes": [{"prompt": "a fox in the snow", "seconds": 2}], "quality": "draft"})
    assert r.status_code == 200
    job_id = r.json()["job_id"]
    job = videogen_jobs.get_job(job_id)
    assert _wait(job)["status"] == "done"
    assert client.get(f"/api/videogen/jobs/{job_id}").json()["status"] == "done"
    assert client.get("/api/videogen/jobs/nope").status_code == 404
    assert client.post("/api/videogen/jobs/nope/cancel").status_code == 404


def test_second_generation_is_refused_with_409(client, gen_env, monkeypatch):
    monkeypatch.setenv("FAKE_MODE", "slow")
    body = {"scenes": [{"prompt": "a long slow shot"}], "quality": "draft"}
    first = client.post("/api/videogen/generate", json=body)
    assert first.status_code == 200
    assert client.post("/api/videogen/generate", json=body).status_code == 409
    client.post(f"/api/videogen/jobs/{first.json()['job_id']}/cancel")
