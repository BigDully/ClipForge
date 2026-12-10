"""Viral mini-series: script writing (local LLM mocked), episode requests, sequential generation
(fake worker, real ffmpeg), badge burn-in, per-episode TikTok captions and the HTTP API."""

import json
import subprocess
import time

import pytest

from app import series, tiktok, tiktok_jobs, videogen, videogen_jobs
from app.ffmpeg_bin import ffmpeg_exe
from test_videogen import gen_env  # noqa: F401  (fixture: temp dirs + fake worker)


def _script_request(**kw):
    return series.ScriptRequest(premise="A lighthouse keeper finds a door that was not there yesterday.", **kw)


GOOD_SCRIPT = {
    "title": "The Door",
    "style": "Mara, 30, short black hair, yellow raincoat. A stormy grey lighthouse.",
    "episodes": [
        {"title": "Ep one", "scenes": [{"prompt": "Mara opens a door that should not exist.", "seconds": 5},
                                       {"prompt": "A cold light spills out.", "seconds": 5}]},
        {"title": "Ep two", "scenes": [{"prompt": "She steps through.", "seconds": 5}]},
    ],
}


class _Resp:
    def __init__(self, content):
        self._content = content

    def raise_for_status(self):
        pass

    def json(self):
        return {"message": {"content": self._content}}


# ------------------------------------------------------------------ script parsing


def test_extract_json_tolerates_fences_and_chatter():
    payload = {"a": {"b": "has } brace and \"quote\""}, "c": [1, 2]}
    for text in (json.dumps(payload), "```json\n" + json.dumps(payload) + "\n```",
                 "Sure! Here you go:\n" + json.dumps(payload) + "\nHope it helps."):
        assert series._extract_json(text) == payload
    for bad in ("no json at all", '{"unterminated": '):
        with pytest.raises(ValueError):
            series._extract_json(bad)


def test_normalize_fits_the_script_to_the_request():
    req = _script_request(episodes=2, scenes_per_episode=2, scene_seconds=5)
    raw = {
        "title": "  T  ", "style": "S",
        "episodes": [
            {"title": "A", "scenes": [{"prompt": "ok scene", "seconds": 99}, {"prompt": "x"}, {"prompt": "second ok", "seconds": "bad"}]},
            {"title": "B", "scenes": [{"prompt": "another", "seconds": 0.5}]},
            {"title": "C (extra)", "scenes": [{"prompt": "dropped episode"}]},
            {"title": "D", "scenes": []},
        ],
    }
    out = series.normalize_script(raw, req, max_seconds=10.0)
    assert out["title"] == "T" and len(out["episodes"]) == 2          # extra episodes dropped
    a, b = out["episodes"]
    assert [s["seconds"] for s in a["scenes"]] == [10.0, 5.0]         # clamped to the engine; bad -> default
    assert [s["prompt"] for s in a["scenes"]] == ["ok scene", "second ok"]  # too-short prompt dropped
    assert b["scenes"][0]["seconds"] == 2.0                           # raised to the minimum
    with pytest.raises(ValueError):
        series.normalize_script({"episodes": [{"scenes": []}]}, req, 10.0)


def test_write_script_asks_the_local_model_and_unloads_it(monkeypatch):
    sent = {}

    def fake_post(url, json=None, timeout=None):
        sent["url"], sent["json"] = url, json
        return _Resp(__import__("json").dumps(GOOD_SCRIPT))

    import requests

    monkeypatch.setattr(series, "llm_model", lambda: "qwen-test")
    monkeypatch.setattr(requests, "post", fake_post)
    out = series.write_script(_script_request(episodes=2, scenes_per_episode=2, genre="mystery", dialogue_language="French"))
    assert out["title"] == "The Door" and len(out["episodes"]) == 2
    body = sent["json"]
    assert body["model"] == "qwen-test" and body["format"] == "json" and body["keep_alive"] == 0
    user = body["messages"][1]["content"]
    assert "exactly 2 episodes" in user and "French" in user and "lighthouse keeper" in user
    system = body["messages"][0]["content"]
    assert "CLIFFHANGER" in system and "HOOK" in system             # the viral structure is in the brief


def test_write_script_retries_once_on_unusable_output(monkeypatch):
    import requests

    replies = iter(["I cannot do JSON, sorry", json.dumps(GOOD_SCRIPT)])
    monkeypatch.setattr(series, "llm_model", lambda: "m")
    monkeypatch.setattr(requests, "post", lambda *a, **k: _Resp(next(replies)))
    assert series.write_script(_script_request())["title"] == "The Door"

    monkeypatch.setattr(requests, "post", lambda *a, **k: _Resp("never json"))
    with pytest.raises(series.ScriptError, match="usable script"):
        series.write_script(_script_request())


def test_write_script_without_a_local_model_explains_what_to_do(monkeypatch):
    monkeypatch.setattr(series, "llm_model", lambda: None)
    with pytest.raises(series.ScriptError, match="Ollama"):
        series.write_script(_script_request())


def test_llm_model_prefers_the_largest_installed_model(monkeypatch):
    import requests

    class R:
        def raise_for_status(self):
            pass

        def json(self):
            return {"models": [{"name": "small", "size": 1}, {"name": "big", "size": 9}, {"name": "nomic-embed", "size": 99}]}

    monkeypatch.delenv("CLIPFORGE_SERIES_LLM", raising=False)
    monkeypatch.setattr(requests, "get", lambda *a, **k: R())
    assert series.llm_model() == "big"
    monkeypatch.setenv("CLIPFORGE_SERIES_LLM", "forced")
    assert series.llm_model() == "forced"


# ------------------------------------------------------------------ episode requests


def _series_request(**kw):
    base = dict(
        title="The Door", style="Mara, yellow raincoat.",
        episodes=[{"title": f"Ep {i}", "scenes": [{"prompt": f"scene {i}a", "seconds": 2}, {"prompt": f"scene {i}b", "seconds": 2}]}
                  for i in (1, 2, 3)],
        quality="draft",
    )
    base.update(kw)
    return series.SeriesRequest(**base)


def test_every_scene_carries_the_style_bible_and_the_part_badge():
    req = _series_request(seed=100)
    r1 = series.episode_request(req, 0, 3, None)
    r2 = series.episode_request(req, 1, 3, {"clip_id": "a" * 32})
    assert r1.scenes[0].prompt == "Mara, yellow raincoat.\n\nscene 1a"
    assert r1.badge == "PARTIE 1/3" and r2.badge == "PARTIE 2/3"
    assert r1.start_from_clip is None and r2.start_from_clip.clip_id == "a" * 32
    assert r1.seed == 100 and r2.seed == 1100                        # one seed family for the series
    assert r2.series.episode == 2 and r2.series.total == 3 and r2.title == "The Door - Ep 2"
    assert series.episode_request(_series_request(badge=False), 0, 3, None).badge is None
    assert series.compose_prompt("", "just a scene") == "just a scene"


def test_series_request_limits():
    with pytest.raises(Exception):
        _series_request(episodes=[])
    with pytest.raises(Exception):
        _series_request(episodes=[{"scenes": [{"prompt": "x"}]}] * (series.MAX_EPISODES + 1))


# ------------------------------------------------------------------ generation


def _wait_run(run, timeout=120):
    end = time.time() + timeout
    while run.snapshot()["status"] != "done" and time.time() < end:
        time.sleep(0.2)
    return run.snapshot()


@pytest.fixture
def recorded_jobs(monkeypatch):
    requests_seen = []
    real = videogen_jobs.start_job

    def spy(req):
        requests_seen.append(req)
        return real(req)

    monkeypatch.setattr(videogen_jobs, "start_job", spy)
    monkeypatch.setattr(series, "POLL_S", 0.1)
    return requests_seen


def test_episodes_are_made_in_order_each_continuing_the_previous(gen_env, recorded_jobs):
    tmp_path, entries = gen_env
    run = series.start_run(_series_request(engine="ltx23"))
    snap = _wait_run(run)
    assert snap["status"] == "done" and [i["status"] for i in snap["items"]] == ["done"] * 3, snap
    assert [r.series.episode for r in recorded_jobs] == [1, 2, 3]
    assert recorded_jobs[0].start_from_clip is None
    # Episode 2 starts from the clip episode 1 produced, episode 3 from episode 2's.
    clip_ids = [i["clip"]["clip_id"] for i in snap["items"]]
    assert recorded_jobs[1].start_from_clip.clip_id == clip_ids[0]
    assert recorded_jobs[2].start_from_clip.clip_id == clip_ids[1]
    assert [e["settings"]["series"]["episode"] for e in entries] == [1, 2, 3]
    assert entries[1]["clips"][0]["title"].startswith("The Door - Ep 2")


def test_a_failed_episode_does_not_stop_the_series_but_breaks_the_chain(gen_env, recorded_jobs):
    req = _series_request(engine="ltx23")
    req.episodes[1].scenes[0].prompt = "EXPLODE this one"
    snap = _wait_run(series.start_run(req))
    assert [i["status"] for i in snap["items"]] == ["done", "failed", "done"], snap
    assert "EXPLODE" in snap["items"][1]["error"] or snap["items"][1]["error"]
    assert recorded_jobs[2].start_from_clip is None   # episode 2 never existed to continue from


def test_only_the_chosen_episodes_are_made(gen_env, recorded_jobs):
    snap = _wait_run(series.start_run(_series_request(engine="ltx23", only=[3, 1, 9])))
    assert [i["episode"] for i in snap["items"]] == [1, 3] and snap["total"] == 3
    assert [r.series.episode for r in recorded_jobs] == [1, 3]
    assert recorded_jobs[1].badge == "PARTIE 3/3"


def test_without_episode_continuity_each_episode_starts_fresh(gen_env, recorded_jobs):
    _wait_run(series.start_run(_series_request(engine="ltx23", episode_continuity=False)))
    assert all(r.start_from_clip is None for r in recorded_jobs)


def test_an_engine_without_start_images_never_gets_one(gen_env, recorded_jobs):
    snap = _wait_run(series.start_run(_series_request(engine="wan22-5b")))
    assert [i["status"] for i in snap["items"]] == ["done"] * 3, snap
    assert all(r.start_from_clip is None for r in recorded_jobs)


def test_the_badge_is_burned_into_the_video(gen_env):
    tmp_path, _ = gen_env

    def top_md5(clip_id):
        out = subprocess.run(
            [ffmpeg_exe(), "-v", "error", "-i", str(tmp_path / "clips" / clip_id / "0.mp4"), "-frames:v", "1",
             "-vf", "crop=1080:300:0:60", "-f", "md5", "-"], capture_output=True, text=True).stdout
        return out.strip()

    def make(badge):
        job = videogen_jobs.start_job(videogen_jobs.VideoGenRequest(
            scenes=[{"prompt": "a calm lake", "seconds": 2}], engine="wan22-5b", quality="draft", badge=badge))
        end = time.time() + 60
        while job.status not in videogen_jobs.TERMINAL and time.time() < end:
            time.sleep(0.1)
        snap = job.snapshot()
        assert snap["status"] == "done", snap
        return snap["clip"]["clip_id"]

    plain, badged = make(None), make("PARTIE 1/6")
    assert top_md5(plain) != top_md5(badged)
    assert not (tmp_path / "clips" / badged / "badge.txt").exists()   # temporary text file cleaned up


def test_cancelling_a_series_stops_the_running_episode(gen_env, recorded_jobs, monkeypatch):
    monkeypatch.setenv("FAKE_MODE", "slow")
    run = series.start_run(_series_request(engine="ltx23"))
    end = time.time() + 30
    while run.current_job is None and time.time() < end:
        time.sleep(0.1)
    run.cancel()
    snap = _wait_run(run, 30)
    assert snap["status"] == "done"
    assert [i["status"] for i in snap["items"]] == ["cancelled"] * 3, snap


def test_a_second_series_is_refused_while_one_runs(gen_env, recorded_jobs, monkeypatch):
    monkeypatch.setenv("FAKE_MODE", "slow")
    first = series.start_run(_series_request(engine="ltx23"))
    with pytest.raises(videogen_jobs.Busy):
        series.start_run(_series_request(engine="ltx23"))
    first.cancel()
    _wait_run(first, 30)


def test_scene_lengths_are_checked_against_the_engine(gen_env):
    long_ep = [{"title": "x", "scenes": [{"prompt": "way too long", "seconds": 15}]}]
    with pytest.raises(ValueError, match="at most"):
        series.start_run(_series_request(episodes=long_ep, engine="ltx23"))


# ------------------------------------------------------------------ TikTok: one caption per episode


def test_each_episode_is_posted_with_its_own_caption(monkeypatch, tmp_path):
    clips = [("a" * 32, 0), ("b" * 32, 0), ("c" * 32, 0)]
    posted = []
    monkeypatch.setattr(tiktok_jobs.history, "clip_path", lambda cid, i: tmp_path / f"{cid}.mp4")
    for cid, _ in clips:
        (tmp_path / f"{cid}.mp4").write_bytes(b"x")
    monkeypatch.setattr(tiktok, "_access_token", lambda: "tok")
    monkeypatch.setattr(tiktok, "query_creator_info", lambda tok: {"privacy_level_options": ["SELF_ONLY"]})
    monkeypatch.setattr(tiktok, "init_video_post", lambda tok, path, title, privacy, **kw: posted.append((path.name, title, kw.get("is_aigc"))) or "p")
    monkeypatch.setattr(tiktok, "fetch_status", lambda tok, pid: {"status": "PUBLISH_COMPLETE"})
    monkeypatch.setattr(tiktok_jobs.history, "is_generated", lambda cid: True)
    batch = tiktok_jobs.start_batch(clips, "fallback", None, ["Part 1/3 #door", "Part 2/3 #door", "Part 3/3 #door"])
    end = time.time() + 20
    while batch.snapshot()["status"] != "done" and time.time() < end:
        time.sleep(0.1)
    assert posted == [("a" * 32 + ".mp4", "Part 1/3 #door", True), ("b" * 32 + ".mp4", "Part 2/3 #door", True),
                      ("c" * 32 + ".mp4", "Part 3/3 #door", True)]


# ------------------------------------------------------------------ HTTP API


def test_series_info_and_script_endpoints(client, monkeypatch):
    monkeypatch.setattr(series, "llm_model", lambda: "qwen-test")
    info = client.get("/api/series/info").json()
    assert info["llm"] == "qwen-test" and {g["id"] for g in info["genres"]} >= {"mystery", "romance", "horror"}

    monkeypatch.setattr(series, "write_script", lambda req: GOOD_SCRIPT)
    r = client.post("/api/series/script", json={"premise": "A lighthouse keeper finds a door.", "episodes": 2})
    assert r.status_code == 200 and r.json()["title"] == "The Door"
    assert client.post("/api/series/script", json={"premise": "short"}).status_code == 422

    def boom(req):
        raise series.ScriptError("no model")

    monkeypatch.setattr(series, "write_script", boom)
    r = client.post("/api/series/script", json={"premise": "A lighthouse keeper finds a door."})
    assert r.status_code == 502 and "no model" in r.json()["detail"]


def test_series_generate_endpoint_flow(client, gen_env, recorded_jobs):
    body = {"title": "API series", "style": "look", "quality": "draft", "engine": "ltx23",
            "episodes": [{"title": "One", "scenes": [{"prompt": "a first scene", "seconds": 2}]},
                         {"title": "Two", "scenes": [{"prompt": "a second scene", "seconds": 2}]}]}
    r = client.post("/api/series/generate", json=body)
    assert r.status_code == 200
    run_id = r.json()["run_id"]
    snap = _wait_run(series.get_run(run_id))
    assert snap["status"] == "done" and client.get(f"/api/series/runs/{run_id}").json()["items"][1]["status"] == "done"
    assert client.get("/api/series/runs/nope").status_code == 404
    assert client.post("/api/series/runs/nope/cancel").status_code == 404


def test_series_generate_requires_the_install(client, monkeypatch):
    monkeypatch.setattr(videogen, "is_installed", lambda: False)
    body = {"title": "t", "episodes": [{"scenes": [{"prompt": "a scene here"}]}]}
    r = client.post("/api/series/generate", json=body)
    assert r.status_code == 400 and "not installed" in r.json()["detail"]


def test_post_batch_validates_the_caption_list(client, monkeypatch):
    monkeypatch.setattr(tiktok, "get_account", lambda: {"open_id": "x"})
    started = {}
    monkeypatch.setattr(tiktok_jobs, "start_batch", lambda refs, cap, priv, caps=None: started.update(caps=caps) or type("B", (), {"id": "b1"})())
    from app import history
    monkeypatch.setattr(history, "clip_path", lambda cid, i: "ok")
    clips = [{"clip_id": "a" * 32, "index": 0}, {"clip_id": "b" * 32, "index": 0}]
    assert client.post("/api/tiktok/post-batch", json={"clips": clips, "captions": ["only one"]}).status_code == 400
    r = client.post("/api/tiktok/post-batch", json={"clips": clips, "captions": ["Part 1", "Part 2"]})
    assert r.status_code == 200 and started["caps"] == ["Part 1", "Part 2"]
