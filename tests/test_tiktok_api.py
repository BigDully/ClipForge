"""HTTP-level behaviour of the /api/tiktok/* endpoints (FastAPI TestClient, no real network)."""

import shutil
import time
import uuid

import pytest

from app import history, tiktok, tiktok_jobs
from app.paths import CLIPS_DIR


def _make_clip():
    clip_id = uuid.uuid4().hex
    d = CLIPS_DIR / clip_id
    d.mkdir(parents=True)
    (d / "0.mp4").write_bytes(b"fake")
    return clip_id


@pytest.fixture
def clip():
    clip_id = _make_clip()
    yield clip_id, 0
    shutil.rmtree(CLIPS_DIR / clip_id, ignore_errors=True)


def test_status_reports_unconfigured_by_default(client):
    body = client.get("/api/tiktok/status").json()
    assert body == {"app_configured": False, "account": None}


def test_saving_and_clearing_app_credentials(client):
    r = client.post("/api/tiktok/app", json={"client_key": "k", "client_secret": "s"})
    assert r.status_code == 200
    assert client.get("/api/tiktok/status").json()["app_configured"] is True

    r = client.delete("/api/tiktok/app")
    assert r.status_code == 200
    assert client.get("/api/tiktok/status").json()["app_configured"] is False


def test_saving_blank_credentials_is_rejected(client):
    r = client.post("/api/tiktok/app", json={"client_key": "", "client_secret": "x"})
    assert r.status_code == 400


def test_saving_credentials_requires_both_fields(client):
    assert client.post("/api/tiktok/app", json={"client_key": "k"}).status_code == 422


def test_login_start_without_an_app_configured_is_a_clean_400(client):
    r = client.post("/api/tiktok/login/start")
    assert r.status_code == 400 and "No TikTok app" in r.json()["detail"]


def test_login_start_and_status_round_trip(client, monkeypatch):
    client.post("/api/tiktok/app", json={"client_key": "k", "client_secret": "s"})
    monkeypatch.setattr(tiktok.webbrowser, "open", lambda url: True)

    r = client.post("/api/tiktok/login/start")
    assert r.status_code == 200
    state = r.json()["state"]
    assert r.json()["authorize_url"].startswith("https://www.tiktok.com/v2/auth/authorize/")

    status = client.get(f"/api/tiktok/login/status/{state}").json()
    assert status["status"] == "pending"

    with tiktok._logins_lock:
        attempt = tiktok._logins.get(state)
    attempt.server.server_close()  # end the callback wait without a real browser round-trip
    attempt.result = {"status": "error", "message": "simulated: no browser in this test"}

    deadline = time.monotonic() + 5
    while status["status"] == "pending" and time.monotonic() < deadline:
        status = client.get(f"/api/tiktok/login/status/{state}").json()
        time.sleep(0.05)
    assert status["status"] == "error"


def test_unknown_login_state_status(client):
    assert client.get("/api/tiktok/login/status/does-not-exist").json()["status"] == "error"


def test_disconnect_account(client):
    tiktok._save_account_raw({
        "open_id": "u1", "access_token": "t", "refresh_token": "r",
        "expires_at": time.time() + 3600, "connected_at": time.time(), "display_name": "Alex", "avatar_url": None,
    })
    assert client.get("/api/tiktok/status").json()["account"]["display_name"] == "Alex"
    r = client.delete("/api/tiktok/account")
    assert r.status_code == 200
    assert client.get("/api/tiktok/status").json()["account"] is None


def test_post_batch_requires_a_connected_account(client, clip):
    r = client.post("/api/tiktok/post-batch", json={
        "clips": [{"clip_id": clip[0], "index": clip[1]}], "caption": "hi",
    })
    assert r.status_code == 400 and "Connect a TikTok account" in r.json()["detail"]


def test_post_batch_rejects_an_invalid_clip_reference(client):
    tiktok._save_account_raw({
        "open_id": "u1", "access_token": "t", "refresh_token": "r",
        "expires_at": time.time() + 3600, "connected_at": time.time(),
    })
    r = client.post("/api/tiktok/post-batch", json={"clips": [{"clip_id": "not-a-real-id", "index": 0}], "caption": "hi"})
    assert r.status_code == 400


def test_post_batch_requires_at_least_one_clip(client):
    tiktok._save_account_raw({
        "open_id": "u1", "access_token": "t", "refresh_token": "r",
        "expires_at": time.time() + 3600, "connected_at": time.time(),
    })
    assert client.post("/api/tiktok/post-batch", json={"clips": [], "caption": "hi"}).status_code == 422


def test_post_batch_starts_and_can_be_polled_and_cancelled(client, clip, monkeypatch):
    tiktok._save_account_raw({
        "open_id": "u1", "access_token": "t", "refresh_token": "r",
        "expires_at": time.time() + 3600, "connected_at": time.time(),
    })
    monkeypatch.setattr(tiktok, "_access_token", lambda: "tok")
    monkeypatch.setattr(tiktok, "query_creator_info", lambda tok: {"privacy_level_options": ["SELF_ONLY"]})
    monkeypatch.setattr(tiktok, "init_video_post", lambda *a, **k: "pub1")
    monkeypatch.setattr(tiktok, "fetch_status", lambda tok, pid: {"status": "PUBLISH_COMPLETE"})

    r = client.post("/api/tiktok/post-batch", json={
        "clips": [{"clip_id": clip[0], "index": clip[1]}], "caption": "shared caption",
    })
    assert r.status_code == 200
    batch_id = r.json()["batch_id"]

    deadline = time.monotonic() + 5
    snap = client.get(f"/api/tiktok/post-batch/{batch_id}").json()
    while snap["status"] != "done" and time.monotonic() < deadline:
        time.sleep(0.05)
        snap = client.get(f"/api/tiktok/post-batch/{batch_id}").json()
    assert snap["items"][0]["status"] == "done"

    assert client.get("/api/tiktok/post-batch/unknown-id").status_code == 404
    assert client.post(f"/api/tiktok/post-batch/{batch_id}/cancel").status_code == 200
    assert client.post("/api/tiktok/post-batch/unknown-id/cancel").status_code == 404


def test_post_batch_caption_length_is_bounded(client, clip):
    tiktok._save_account_raw({
        "open_id": "u1", "access_token": "t", "refresh_token": "r",
        "expires_at": time.time() + 3600, "connected_at": time.time(),
    })
    r = client.post("/api/tiktok/post-batch", json={
        "clips": [{"clip_id": clip[0], "index": clip[1]}], "caption": "x" * 5000,
    })
    assert r.status_code == 422
