"""TikTok integration: chunk math, PKCE/OAuth loopback, rate limiting, API calls, error mapping.

No real network call is ever made here — `requests` is monkeypatched throughout, since
exercising the live TikTok API would need a real developer app and a real account.
"""

import io
import json
import threading
import time
import urllib.request
from types import SimpleNamespace

import pytest

from app import tiktok


class FakeResponse:
    def __init__(self, data, status=200):
        self._data, self.status_code = data, status

    def json(self):
        return self._data


class FakeRequests:
    """Records every call and answers from a script: {method: [(matcher, response), ...]}."""

    def __init__(self):
        self.calls = []
        self.script = {"post": [], "put": []}

    def _answer(self, method, url, **kwargs):
        self.calls.append((method, url, kwargs))
        for matcher, response in self.script[method]:
            if matcher(url, kwargs):
                if isinstance(response, Exception):
                    raise response
                return response
        raise AssertionError(f"no scripted response for {method} {url}")

    def post(self, url, **kwargs):
        return self._answer("post", url, **kwargs)

    def put(self, url, **kwargs):
        return self._answer("put", url, **kwargs)


@pytest.fixture
def fake_requests(monkeypatch):
    fake = FakeRequests()
    import requests

    monkeypatch.setattr(requests, "post", fake.post)
    monkeypatch.setattr(requests, "put", fake.put)
    return fake


def any_url(*_a, **_k):
    return True


# --------------------------------------------------------------------------- #
# App credentials
# --------------------------------------------------------------------------- #
def test_no_app_configured_by_default():
    assert tiktok.app_configured() is False
    assert tiktok.app_credentials() is None


def test_saving_and_loading_app_credentials():
    tiktok.save_app_credentials(" key123 ", " secret456 ")
    assert tiktok.app_configured() is True
    assert tiktok.app_credentials() == ("key123", "secret456")


def test_env_vars_take_precedence_over_the_file(monkeypatch):
    tiktok.save_app_credentials("file-key", "file-secret")
    monkeypatch.setenv("CLIPFORGE_TIKTOK_CLIENT_KEY", "env-key")
    monkeypatch.setenv("CLIPFORGE_TIKTOK_CLIENT_SECRET", "env-secret")
    assert tiktok.app_credentials() == ("env-key", "env-secret")


def test_saving_rejects_blank_credentials():
    with pytest.raises(tiktok.TikTokError):
        tiktok.save_app_credentials("", "secret")
    with pytest.raises(tiktok.TikTokError):
        tiktok.save_app_credentials("key", "   ")


def test_clearing_app_credentials_also_disconnects_the_account(tmp_path):
    tiktok.save_app_credentials("key", "secret")
    tiktok.TIKTOK_ACCOUNT_FILE.write_text(json.dumps({"open_id": "u1"}), encoding="utf-8")
    tiktok.clear_app_credentials()
    assert tiktok.app_configured() is False
    assert tiktok.get_account() is None


def test_a_corrupt_app_file_is_treated_as_unconfigured():
    tiktok.TIKTOK_APP_FILE.parent.mkdir(parents=True, exist_ok=True)
    tiktok.TIKTOK_APP_FILE.write_text("{not json", encoding="utf-8")
    assert tiktok.app_credentials() is None


def test_actions_without_an_app_configured_fail_clearly():
    with pytest.raises(tiktok.TikTokError, match="No TikTok app is configured"):
        tiktok.start_login()
    # _access_token checks for a connected account before the app itself; connect one
    # (without ever configuring an app) to reach the "no app configured" message there too.
    tiktok._save_account_raw({
        "open_id": "u1", "access_token": "old", "refresh_token": "r1",
        "expires_at": time.time() - 10, "connected_at": time.time(),
    })
    with pytest.raises(tiktok.TikTokError, match="No TikTok app is configured"):
        tiktok._access_token()


# --------------------------------------------------------------------------- #
# Chunk planning (exact TikTok rule: 5-64 MB, last chunk absorbs the remainder)
# --------------------------------------------------------------------------- #
MB = 1024 * 1024


@pytest.mark.parametrize("size,expected", [
    (1, (1, 1)),                          # tiny file: whole file as one (sub-5MB) chunk
    (5 * MB, (5 * MB, 1)),
    (5 * MB - 1, (5 * MB - 1, 1)),
    (64 * MB, (64 * MB, 1)),               # exactly one max-size chunk
    (64 * MB + 1, (64 * MB, 1)),           # just over: still 1 chunk, absorbing the 1 extra byte
    (100 * MB, (64 * MB, 1)),              # last chunk absorbs the remainder (36 MB) rather than being < 5MB
    (128 * MB, (64 * MB, 2)),
    (128 * MB + 10, (64 * MB, 2)),
])
def test_chunk_plan(size, expected):
    assert tiktok.plan_chunks(size) == expected


def test_every_chunk_of_the_plan_is_valid_per_tiktoks_rule():
    """chunk_size in [5MB, 64MB] (or == the whole file if smaller), and the actual
    last PUT (which absorbs the remainder) is never below chunk_size."""
    for size in (1, 4 * MB, 5 * MB, 5 * MB + 1, 30 * MB, 64 * MB, 64 * MB + 1, 100 * MB, 4 * 1024 * MB):
        chunk_size, total = tiktok.plan_chunks(size)
        assert 1 <= total <= 1000
        if size > tiktok.MIN_CHUNK:
            assert tiktok.MIN_CHUNK <= chunk_size <= tiktok.MAX_CHUNK
        last_chunk_bytes = size - (total - 1) * chunk_size
        assert last_chunk_bytes >= chunk_size  # never smaller than a regular chunk


def test_empty_file_is_rejected():
    with pytest.raises(tiktok.TikTokError):
        tiktok.plan_chunks(0)


# --------------------------------------------------------------------------- #
# Title / caption truncation (2200 UTF-16 code units)
# --------------------------------------------------------------------------- #
def test_short_captions_are_untouched():
    assert tiktok._prepare_title("Check this out! #shorts") == "Check this out! #shorts"


def test_long_captions_are_truncated_to_the_utf16_limit():
    caption = "a" * 3000
    out = tiktok._prepare_title(caption)
    assert len(out.encode("utf-16-le")) // 2 == tiktok.MAX_TITLE_UTF16_UNITS
    assert out == "a" * tiktok.MAX_TITLE_UTF16_UNITS


def test_truncation_does_not_split_a_surrogate_pair():
    """An emoji is 2 UTF-16 units; truncating mid-character must not corrupt the string."""
    caption = "a" * (tiktok.MAX_TITLE_UTF16_UNITS - 1) + "😀" + "b" * 50
    out = tiktok._prepare_title(caption)
    out.encode("utf-16-le")  # raises if a lone surrogate slipped through
    assert len(out) <= tiktok.MAX_TITLE_UTF16_UNITS


# --------------------------------------------------------------------------- #
# Privacy level selection
# --------------------------------------------------------------------------- #
def test_prefers_the_requested_level_when_allowed():
    assert tiktok.choose_privacy_level(["SELF_ONLY", "PUBLIC_TO_EVERYONE"], "SELF_ONLY") == "SELF_ONLY"


def test_falls_back_to_the_most_public_allowed_level():
    assert tiktok.choose_privacy_level(["SELF_ONLY", "FOLLOWER_OF_CREATOR"], "PUBLIC_TO_EVERYONE") == "FOLLOWER_OF_CREATOR"
    assert tiktok.choose_privacy_level(["SELF_ONLY"], None) == "SELF_ONLY"
    assert tiktok.choose_privacy_level(["PUBLIC_TO_EVERYONE", "SELF_ONLY"], None) == "PUBLIC_TO_EVERYONE"


def test_no_available_privacy_level_is_an_error():
    with pytest.raises(tiktok.TikTokError):
        tiktok.choose_privacy_level([], None)


# --------------------------------------------------------------------------- #
# Rate limiting: 6/min (init), 30/min (status)
# --------------------------------------------------------------------------- #
def test_rate_limiter_paces_calls_without_dropping_any(monkeypatch):
    limiter = tiktok._RateLimiter(3, 0.3)
    times = []
    for _ in range(7):
        limiter.wait()
        times.append(time.monotonic())
    # any 3 consecutive calls must span at least ~the window
    for i in range(len(times) - 3):
        assert times[i + 3] - times[i] >= 0.3 - 0.05


def test_rate_limiter_does_not_sleep_when_under_the_limit():
    limiter = tiktok._RateLimiter(10, 60.0)
    t0 = time.monotonic()
    for _ in range(5):
        limiter.wait()
    assert time.monotonic() - t0 < 0.2


def test_rate_limiter_is_safe_under_concurrency():
    limiter = tiktok._RateLimiter(5, 0.4)
    errors = []

    def worker():
        try:
            for _ in range(3):
                limiter.wait()
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(4)]
    [t.start() for t in threads]
    [t.join(timeout=5) for t in threads]
    assert not errors and not any(t.is_alive() for t in threads)


# --------------------------------------------------------------------------- #
# API calls (creator_info, init, status) — all against a fake `requests`
# --------------------------------------------------------------------------- #
def test_query_creator_info_success(fake_requests):
    fake_requests.script["post"].append((any_url, FakeResponse({
        "data": {"privacy_level_options": ["SELF_ONLY"], "creator_nickname": "Alex"},
        "error": {"code": "ok"},
    })))
    info = tiktok.query_creator_info("tok")
    assert info["creator_nickname"] == "Alex"
    method, url, kwargs = fake_requests.calls[0]
    assert url == tiktok.CREATOR_INFO_URL and kwargs["headers"]["Authorization"] == "Bearer tok"


def test_query_creator_info_error_is_raised_with_a_message(fake_requests):
    fake_requests.script["post"].append((any_url, FakeResponse({"error": {"code": "access_token_invalid", "message": "bad token"}}, status=401)))
    with pytest.raises(tiktok.TikTokError, match="bad token"):
        tiktok.query_creator_info("tok")


def test_query_creator_info_network_failure(fake_requests):
    fake_requests.script["post"].append((any_url, ConnectionError("dns fail")))
    with pytest.raises(tiktok.TikTokError, match="Could not reach TikTok"):
        tiktok.query_creator_info("tok")


def test_init_video_post_uploads_in_the_planned_chunks(fake_requests, tmp_path):
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"x" * (70 * MB))  # -> 2 chunks of 64MB then... see plan: total=1, last absorbs remainder
    fake_requests.script["post"].append((
        lambda url, kw: url == tiktok.INIT_URL,
        FakeResponse({"data": {"upload_url": "https://up.example/x", "publish_id": "pub1"}, "error": {"code": "ok"}}),
    ))
    fake_requests.script["put"].append((any_url, FakeResponse({}, status=201)))

    publish_id = tiktok.init_video_post("tok", video, "My caption", "SELF_ONLY")
    assert publish_id == "pub1"

    init_call = next(c for c in fake_requests.calls if c[0] == "post")
    body = init_call[2]["json"]
    assert body["post_info"]["title"] == "My caption"
    assert body["post_info"]["privacy_level"] == "SELF_ONLY"
    assert body["source_info"]["source"] == "FILE_UPLOAD"
    assert body["source_info"]["video_size"] == 70 * MB

    put_calls = [c for c in fake_requests.calls if c[0] == "put"]
    assert len(put_calls) == 1  # 70MB fits TikTok's "1 chunk, oversized last chunk" rule
    assert put_calls[0][2]["headers"]["Content-Range"] == f"bytes 0-{70 * MB - 1}/{70 * MB}"
    assert put_calls[0][1] == "https://up.example/x"


def test_init_video_post_splits_large_files_into_multiple_puts(fake_requests, tmp_path):
    video = tmp_path / "clip.mp4"
    size = 150 * MB
    video.write_bytes(b"y" * size)
    fake_requests.script["post"].append((
        lambda url, kw: url == tiktok.INIT_URL,
        FakeResponse({"data": {"upload_url": "https://up.example/x", "publish_id": "pub2"}, "error": {"code": "ok"}}),
    ))
    fake_requests.script["put"].append((any_url, FakeResponse({}, status=200)))

    tiktok.init_video_post("tok", video, "cap", "SELF_ONLY")
    put_calls = [c for c in fake_requests.calls if c[0] == "put"]
    chunk_size, total = tiktok.plan_chunks(size)
    assert len(put_calls) == total
    ranges = [c[2]["headers"]["Content-Range"] for c in put_calls]
    assert ranges[0] == f"bytes 0-{chunk_size - 1}/{size}"
    assert ranges[-1] == f"bytes {(total - 1) * chunk_size}-{size - 1}/{size}"
    # every byte range is covered exactly once, in order, with no gap or overlap
    covered = 0
    for r in ranges:
        first, rest = r[len("bytes "):].split("-")
        last = int(rest.split("/")[0])
        assert int(first) == covered
        covered = last + 1
    assert covered == size


def test_init_video_post_maps_the_unaudited_app_error(fake_requests, tmp_path):
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"z" * 1000)
    fake_requests.script["post"].append((any_url, FakeResponse(
        {"error": {"code": "unaudited_client_can_only_post_to_private_accounts", "message": "raw"}}, status=403
    )))
    with pytest.raises(tiktok.TikTokError, match="has not been reviewed"):
        tiktok.init_video_post("tok", video, "cap", "PUBLIC_TO_EVERYONE")


def test_init_video_post_upload_failure_raises(fake_requests, tmp_path):
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"z" * 1000)
    fake_requests.script["post"].append((any_url, FakeResponse({"data": {"upload_url": "https://up/x", "publish_id": "p"}, "error": {"code": "ok"}})))
    fake_requests.script["put"].append((any_url, FakeResponse({}, status=500)))
    with pytest.raises(tiktok.TikTokError, match="rejected part of the upload"):
        tiktok.init_video_post("tok", video, "cap", "SELF_ONLY")


def test_fetch_status_success(fake_requests):
    fake_requests.script["post"].append((any_url, FakeResponse({"data": {"status": "PUBLISH_COMPLETE"}, "error": {"code": "ok"}})))
    assert tiktok.fetch_status("tok", "pub1")["status"] == "PUBLISH_COMPLETE"


def test_fetch_status_error(fake_requests):
    fake_requests.script["post"].append((any_url, FakeResponse({"error": {"code": "some_error", "message": "nope"}}, status=400)))
    with pytest.raises(tiktok.TikTokError, match="nope"):
        tiktok.fetch_status("tok", "pub1")


# --------------------------------------------------------------------------- #
# Token refresh
# --------------------------------------------------------------------------- #
def test_a_fresh_token_is_reused_without_a_network_call(fake_requests):
    tiktok.save_app_credentials("key", "secret")
    tiktok._save_account_raw({
        "open_id": "u1", "access_token": "still-good", "refresh_token": "r1",
        "expires_at": time.time() + 3600, "connected_at": time.time(),
    })
    assert tiktok._access_token() == "still-good"
    assert fake_requests.calls == []


def test_an_expiring_token_is_refreshed_and_the_new_one_persisted(fake_requests):
    tiktok.save_app_credentials("key", "secret")
    tiktok._save_account_raw({
        "open_id": "u1", "access_token": "old", "refresh_token": "r1",
        "expires_at": time.time() + 10, "connected_at": time.time(),
    })
    fake_requests.script["post"].append((any_url, FakeResponse({"access_token": "new", "refresh_token": "r2", "expires_in": 3600})))

    assert tiktok._access_token() == "new"
    stored = json.loads(tiktok.TIKTOK_ACCOUNT_FILE.read_text(encoding="utf-8"))
    assert stored["access_token"] == "new" and stored["refresh_token"] == "r2"


def test_a_revoked_refresh_token_disconnects_the_account_with_a_clear_message(fake_requests):
    tiktok.save_app_credentials("key", "secret")
    tiktok._save_account_raw({
        "open_id": "u1", "access_token": "old", "refresh_token": "bad",
        "expires_at": time.time() - 10, "connected_at": time.time(),
    })
    fake_requests.script["post"].append((any_url, FakeResponse({"error_description": "invalid_grant"}, status=400)))
    with pytest.raises(tiktok.TikTokError, match="Reconnect"):
        tiktok._access_token()
    assert tiktok.get_account() is None


def test_no_account_connected_is_a_clear_error():
    tiktok.save_app_credentials("key", "secret")
    with pytest.raises(tiktok.TikTokError, match="No TikTok account is connected"):
        tiktok._access_token()


# --------------------------------------------------------------------------- #
# OAuth loopback flow (PKCE, CSRF state, the local HTTP server)
# --------------------------------------------------------------------------- #
def test_start_login_builds_a_valid_pkce_authorize_url(monkeypatch):
    tiktok.save_app_credentials("my-client-key", "secret")
    monkeypatch.setattr(tiktok.webbrowser, "open", lambda url: True)
    result = tiktok.start_login()
    try:
        assert "authorize_url" in result and "state" in result
        from urllib.parse import parse_qs, urlparse

        qs = parse_qs(urlparse(result["authorize_url"]).query)
        assert qs["client_key"] == ["my-client-key"]
        assert qs["scope"] == ["user.info.basic,video.publish"]
        assert qs["code_challenge_method"] == ["S256"]
        assert qs["state"] == [result["state"]]
        assert qs["redirect_uri"][0].startswith("http://127.0.0.1:")
    finally:
        with tiktok._logins_lock:
            attempt = tiktok._logins.pop(result["state"], None)
        if attempt:
            attempt.server.server_close()


def _hit_callback(port: int, **params) -> None:
    from urllib.parse import urlencode

    urllib.request.urlopen(f"http://127.0.0.1:{port}/?{urlencode(params)}", timeout=5).read()


def test_full_login_round_trip_exchanges_the_code(monkeypatch, fake_requests):
    tiktok.save_app_credentials("key", "secret")
    monkeypatch.setattr(tiktok.webbrowser, "open", lambda url: True)
    fake_requests.script["post"].append((
        lambda url, kw: url == tiktok.TOKEN_URL,
        FakeResponse({"access_token": "at1", "refresh_token": "rt1", "expires_in": 3600, "open_id": "u42"}),
    ))
    fake_requests.script["post"].append((
        lambda url, kw: url == tiktok.CREATOR_INFO_URL,
        FakeResponse({"data": {"creator_nickname": "Alex", "creator_avatar_url": "http://a"}, "error": {"code": "ok"}}),
    ))

    start = tiktok.start_login()
    with tiktok._logins_lock:
        port = tiktok._logins[start["state"]].port
    _hit_callback(port, code="abc123", state=start["state"])

    deadline = time.monotonic() + 5
    status = {"status": "pending"}
    while time.monotonic() < deadline and status["status"] == "pending":
        status = tiktok.login_status(start["state"])
        if status["status"] == "pending":
            time.sleep(0.05)

    assert status["status"] == "success"
    assert status["account"]["open_id"] == "u42" and status["account"]["display_name"] == "Alex"
    assert "access_token" not in status["account"], "tokens must never reach the frontend"

    token_call = next(c for c in fake_requests.calls if c[1] == tiktok.TOKEN_URL)
    assert token_call[2]["data"]["grant_type"] == "authorization_code"
    assert token_call[2]["data"]["code"] == "abc123"
    assert "code_verifier" in token_call[2]["data"]


def test_a_state_mismatch_is_rejected_as_a_csrf_check(monkeypatch, fake_requests):
    tiktok.save_app_credentials("key", "secret")
    monkeypatch.setattr(tiktok.webbrowser, "open", lambda url: True)
    start = tiktok.start_login()
    with tiktok._logins_lock:
        port = tiktok._logins[start["state"]].port
    _hit_callback(port, code="abc123", state="not-the-right-state")

    deadline = time.monotonic() + 5
    status = {"status": "pending"}
    while time.monotonic() < deadline and status["status"] == "pending":
        status = tiktok.login_status(start["state"])
        if status["status"] == "pending":
            time.sleep(0.05)
    assert status["status"] == "error" and "State mismatch" in status["message"]
    assert fake_requests.calls == [], "a mismatched state must never reach the token exchange"


def test_tiktok_declining_the_login_is_reported(monkeypatch):
    tiktok.save_app_credentials("key", "secret")
    monkeypatch.setattr(tiktok.webbrowser, "open", lambda url: True)
    start = tiktok.start_login()
    with tiktok._logins_lock:
        port = tiktok._logins[start["state"]].port
    _hit_callback(port, error="access_denied", state=start["state"])

    deadline = time.monotonic() + 5
    status = {"status": "pending"}
    while time.monotonic() < deadline and status["status"] == "pending":
        status = tiktok.login_status(start["state"])
        if status["status"] == "pending":
            time.sleep(0.05)
    assert status["status"] == "error" and "declined" in status["message"]


def test_an_unknown_login_state_is_reported_cleanly():
    assert tiktok.login_status("never-started")["status"] == "error"


def test_browser_open_failure_does_not_break_the_login_start(monkeypatch):
    tiktok.save_app_credentials("key", "secret")

    def boom(url):
        raise RuntimeError("no display")

    monkeypatch.setattr(tiktok.webbrowser, "open", boom)
    result = tiktok.start_login()
    assert "authorize_url" in result
    with tiktok._logins_lock:
        attempt = tiktok._logins.pop(result["state"], None)
    if attempt:
        attempt.server.server_close()
