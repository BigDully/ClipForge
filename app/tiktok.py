"""TikTok Content Posting API - OAuth login and Direct Post.

Requires the user to register their OWN free TikTok developer app (client_key +
client_secret) at developers.tiktok.com and add the Content Posting API product
with the ``video.publish`` scope - TikTok issues credentials per app, not per
end-user, so there is no shared key ClipForge could ship with. See README.md for
the step-by-step setup. Until that app passes TikTok's review, it can only post
**privately** (``SELF_ONLY``) - a TikTok-side restriction, not a ClipForge one.

Login uses the OAuth 2.0 authorization-code + PKCE flow via a loopback HTTP
server on 127.0.0.1 (TikTok's "Login Kit for Desktop"): the system browser opens
TikTok's consent screen, TikTok redirects back to that local server with a code,
which is exchanged for tokens. Everything (app credentials, tokens) is stored
locally in ``config/`` - see ``app.paths`` - and never leaves the machine except
in calls to TikTok's own API.

Posting is a chunked upload (``source_info.source = "FILE_UPLOAD"``): TikTok
requires each chunk to be 5-64 MB, except the last, which absorbs whatever is
left over (verified against the published API reference).
"""

from __future__ import annotations

import base64
import hashlib
import http.server
import json
import logging
import os
import secrets
import threading
import time
import webbrowser
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

from .paths import TIKTOK_ACCOUNT_FILE, TIKTOK_APP_FILE

logger = logging.getLogger(__name__)

API_BASE = "https://open.tiktokapis.com"
AUTHORIZE_URL = "https://www.tiktok.com/v2/auth/authorize/"
TOKEN_URL = f"{API_BASE}/v2/oauth/token/"
CREATOR_INFO_URL = f"{API_BASE}/v2/post/publish/creator_info/query/"
INIT_URL = f"{API_BASE}/v2/post/publish/video/init/"
STATUS_URL = f"{API_BASE}/v2/post/publish/status/fetch/"
SCOPES = "user.info.basic,video.publish"

MIN_CHUNK = 5 * 1024 * 1024
MAX_CHUNK = 64 * 1024 * 1024
MAX_TITLE_UTF16_UNITS = 2200
LOGIN_TIMEOUT_S = 300.0
REQUEST_TIMEOUT_S = 30.0
UPLOAD_TIMEOUT_S = 300.0
TOKEN_REFRESH_MARGIN_S = 120.0

PRIVACY_PREFERENCE = ["PUBLIC_TO_EVERYONE", "FOLLOWER_OF_CREATOR", "MUTUAL_FOLLOW_FRIENDS", "SELF_ONLY"]


class TikTokError(Exception):
    """Any failure talking to TikTok, or a missing/expired local setup. Message is user-facing."""


# --------------------------------------------------------------------------- #
# App credentials (per-developer-app, not per-user)
# --------------------------------------------------------------------------- #
def app_credentials() -> Optional[tuple[str, str]]:
    """(client_key, client_secret) from env vars, else the local config file."""
    env_key, env_secret = os.environ.get("CLIPFORGE_TIKTOK_CLIENT_KEY"), os.environ.get("CLIPFORGE_TIKTOK_CLIENT_SECRET")
    if env_key and env_secret:
        return env_key.strip(), env_secret.strip()
    if TIKTOK_APP_FILE.is_file():
        try:
            data = json.loads(TIKTOK_APP_FILE.read_text(encoding="utf-8"))
            key, secret = (data.get("client_key") or "").strip(), (data.get("client_secret") or "").strip()
            return (key, secret) if key and secret else None
        except (OSError, ValueError):
            return None
    return None


def app_configured() -> bool:
    return app_credentials() is not None


def save_app_credentials(client_key: str, client_secret: str) -> None:
    client_key, client_secret = client_key.strip(), client_secret.strip()
    if not client_key or not client_secret:
        raise TikTokError("A client key and client secret are both required.")
    TIKTOK_APP_FILE.parent.mkdir(parents=True, exist_ok=True)
    TIKTOK_APP_FILE.write_text(json.dumps({"client_key": client_key, "client_secret": client_secret}), encoding="utf-8")


def clear_app_credentials() -> None:
    TIKTOK_APP_FILE.unlink(missing_ok=True)
    disconnect_account()  # tokens were issued to the old app; they are worthless without it


def _require_app_credentials() -> tuple[str, str]:
    creds = app_credentials()
    if not creds:
        raise TikTokError(
            "No TikTok app is configured. Add your TikTok developer app's client key and "
            "secret in Settings (see the README for how to create one)."
        )
    return creds


# --------------------------------------------------------------------------- #
# Connected account (tokens)
# --------------------------------------------------------------------------- #
_account_lock = threading.Lock()


def _load_account_raw() -> Optional[dict]:
    if not TIKTOK_ACCOUNT_FILE.is_file():
        return None
    try:
        return json.loads(TIKTOK_ACCOUNT_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _save_account_raw(data: dict) -> None:
    TIKTOK_ACCOUNT_FILE.parent.mkdir(parents=True, exist_ok=True)
    TIKTOK_ACCOUNT_FILE.write_text(json.dumps(data), encoding="utf-8")


def get_account() -> Optional[dict]:
    """Public view of the connected account (no tokens) for the UI, or None."""
    with _account_lock:
        data = _load_account_raw()
    if not data:
        return None
    return {
        "open_id": data.get("open_id"),
        "display_name": data.get("display_name"),
        "avatar_url": data.get("avatar_url"),
        "connected_at": data.get("connected_at"),
    }


def disconnect_account() -> None:
    with _account_lock:
        TIKTOK_ACCOUNT_FILE.unlink(missing_ok=True)


def _access_token() -> str:
    """A valid access token for the connected account, refreshing it if it is about to expire.

    Raises TikTokError (telling the user to reconnect) if there is no account or the
    refresh token itself has expired or was revoked.
    """
    with _account_lock:
        data = _load_account_raw()
        if not data:
            raise TikTokError("No TikTok account is connected. Connect one first.")
        if time.time() < data.get("expires_at", 0) - TOKEN_REFRESH_MARGIN_S:
            return data["access_token"]

        client_key, client_secret = _require_app_credentials()
        import requests

        try:
            resp = requests.post(
                TOKEN_URL,
                data={
                    "client_key": client_key, "client_secret": client_secret,
                    "grant_type": "refresh_token", "refresh_token": data["refresh_token"],
                },
                headers={"Content-Type": "application/x-www-form-urlencoded"},
                timeout=REQUEST_TIMEOUT_S,
            )
            body = resp.json()
        except Exception as exc:  # noqa: BLE001
            raise TikTokError(f"Could not reach TikTok to refresh the connection: {exc}") from exc
        if resp.status_code != 200 or "access_token" not in body:
            TIKTOK_ACCOUNT_FILE.unlink(missing_ok=True)
            raise TikTokError(
                "Your TikTok connection has expired or was revoked. Reconnect your account in Settings."
            )
        now = time.time()
        data.update({
            "access_token": body["access_token"],
            "refresh_token": body.get("refresh_token", data["refresh_token"]),  # TikTok rotates this
            "expires_at": now + float(body.get("expires_in", 3600)),
        })
        _save_account_raw(data)
        return data["access_token"]


# --------------------------------------------------------------------------- #
# PKCE + the OAuth loopback flow
# --------------------------------------------------------------------------- #
def _b64url(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


@dataclass
class _LoginAttempt:
    state: str
    code_verifier: str
    port: int
    server: http.server.HTTPServer
    result: Optional[dict] = None   # {"status": "success"|"error", ...} once the callback lands
    started_at: float = 0.0


_logins: dict[str, _LoginAttempt] = {}
_logins_lock = threading.Lock()


def _make_callback_handler(attempt: _LoginAttempt):
    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a):  # noqa: D401 - silence per-request console logging
            pass

        def do_GET(self):
            from urllib.parse import parse_qs, urlparse

            qs = parse_qs(urlparse(self.path).query)
            error = (qs.get("error") or [None])[0]
            code = (qs.get("code") or [None])[0]
            state = (qs.get("state") or [None])[0]
            if state != attempt.state:
                attempt.result = {"status": "error", "message": "State mismatch — the login was not started by this app."}
            elif error:
                attempt.result = {"status": "error", "message": f"TikTok declined the login ({error})."}
            elif not code:
                attempt.result = {"status": "error", "message": "TikTok did not send back an authorization code."}
            else:
                attempt.result = {"status": "success", "code": code}

            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            ok = attempt.result["status"] == "success"
            msg = "You're connected — you can close this tab and go back to ClipForge." if ok \
                else f"Could not connect: {attempt.result['message']} You can close this tab and try again."
            self.wfile.write(f"<html><body style='font-family:sans-serif;padding:2em'>{msg}</body></html>".encode())

        def handle_one_request(self):
            super().handle_one_request()

    return Handler


def start_login() -> dict:
    """Begin an OAuth login: opens the system browser, returns {state, authorize_url}.

    Poll ``login_status(state)`` until it stops returning "pending".
    """
    client_key, _ = _require_app_credentials()

    code_verifier = _b64url(secrets.token_bytes(64))
    code_challenge = _b64url(hashlib.sha256(code_verifier.encode("ascii")).digest())
    state = _b64url(secrets.token_bytes(16))

    server = http.server.HTTPServer(("127.0.0.1", 0), http.server.BaseHTTPRequestHandler)
    port = server.server_address[1]
    attempt = _LoginAttempt(state=state, code_verifier=code_verifier, port=port, server=server, started_at=time.time())
    server.RequestHandlerClass = _make_callback_handler(attempt)

    with _logins_lock:
        _logins[state] = attempt
    threading.Thread(target=_serve_one, args=(attempt,), daemon=True).start()

    redirect_uri = f"http://127.0.0.1:{port}/"
    from urllib.parse import urlencode

    query = urlencode({
        "client_key": client_key, "response_type": "code", "scope": SCOPES,
        "redirect_uri": redirect_uri, "state": state,
        "code_challenge": code_challenge, "code_challenge_method": "S256",
    })
    authorize_url = f"{AUTHORIZE_URL}?{query}"
    try:
        webbrowser.open(authorize_url)
    except Exception:  # noqa: BLE001 - the frontend also shows the link to click manually
        logger.warning("Could not auto-open the browser for TikTok login.", exc_info=True)
    return {"state": state, "authorize_url": authorize_url}


def _serve_one(attempt: _LoginAttempt) -> None:
    attempt.server.timeout = LOGIN_TIMEOUT_S
    try:
        attempt.server.handle_request()
    except Exception:  # noqa: BLE001
        logger.warning("TikTok login callback server failed.", exc_info=True)
    finally:
        try:
            attempt.server.server_close()
        except OSError:
            pass
        if attempt.result is None:
            attempt.result = {"status": "error", "message": "Timed out waiting for TikTok to redirect back."}


def login_status(state: str) -> dict:
    """{"status": "pending"} while waiting, else "success" (with the account) or "error"."""
    with _logins_lock:
        attempt = _logins.get(state)
    if attempt is None:
        return {"status": "error", "message": "Unknown or expired login attempt."}
    if attempt.result is None:
        if time.time() - attempt.started_at > LOGIN_TIMEOUT_S + 10:
            return {"status": "error", "message": "Timed out waiting for TikTok to redirect back."}
        return {"status": "pending"}

    with _logins_lock:
        _logins.pop(state, None)
    if attempt.result["status"] == "error":
        return attempt.result
    try:
        account = _exchange_code(attempt.result["code"], attempt.code_verifier, attempt.port)
    except TikTokError as exc:
        return {"status": "error", "message": str(exc)}
    return {"status": "success", "account": account}


def _exchange_code(code: str, code_verifier: str, port: int) -> dict:
    client_key, client_secret = _require_app_credentials()
    import requests

    try:
        resp = requests.post(
            TOKEN_URL,
            data={
                "client_key": client_key, "client_secret": client_secret, "code": code,
                "grant_type": "authorization_code", "redirect_uri": f"http://127.0.0.1:{port}/",
                "code_verifier": code_verifier,
            },
            headers={"Content-Type": "application/x-www-form-urlencoded"},
            timeout=REQUEST_TIMEOUT_S,
        )
        body = resp.json()
    except Exception as exc:  # noqa: BLE001
        raise TikTokError(f"Could not reach TikTok: {exc}") from exc
    if resp.status_code != 200 or "access_token" not in body:
        raise TikTokError(body.get("error_description") or body.get("error") or "TikTok rejected the login.")

    now = time.time()
    account = {
        "open_id": body.get("open_id"),
        "access_token": body["access_token"],
        "refresh_token": body["refresh_token"],
        "expires_at": now + float(body.get("expires_in", 3600)),
        "connected_at": now,
        "display_name": None,
        "avatar_url": None,
    }
    try:  # best-effort: a nicer display name/avatar for the UI, never fatal
        info = query_creator_info(account["access_token"])
        account["display_name"] = info.get("creator_nickname") or info.get("creator_username")
        account["avatar_url"] = info.get("creator_avatar_url")
    except TikTokError:
        pass

    with _account_lock:
        _save_account_raw(account)
    return get_account()


# --------------------------------------------------------------------------- #
# Rate limiting - TikTok caps: 6 req/min per token on init, 30 req/min on status
# --------------------------------------------------------------------------- #
class _RateLimiter:
    def __init__(self, max_calls: int, per_seconds: float):
        self.max_calls, self.per_seconds = max_calls, per_seconds
        self._calls: list[float] = []
        self._lock = threading.Lock()

    def wait(self) -> None:
        with self._lock:
            now = time.time()
            self._calls = [t for t in self._calls if now - t < self.per_seconds]
            if len(self._calls) >= self.max_calls:
                sleep_for = self.per_seconds - (now - self._calls[0]) + 0.05
            else:
                sleep_for = 0.0
            self._calls.append(now + max(0.0, sleep_for))
        if sleep_for > 0:
            time.sleep(sleep_for)


_init_limiter = _RateLimiter(6, 60.0)
_status_limiter = _RateLimiter(30, 60.0)


# --------------------------------------------------------------------------- #
# Posting
# --------------------------------------------------------------------------- #
def query_creator_info(access_token: str) -> dict:
    """Must be called fresh before every post: privacy options can change per creator."""
    import requests

    try:
        resp = requests.post(
            CREATOR_INFO_URL,
            headers={"Authorization": f"Bearer {access_token}", "Content-Type": "application/json; charset=UTF-8"},
            json={}, timeout=REQUEST_TIMEOUT_S,
        )
        body = resp.json()
    except Exception as exc:  # noqa: BLE001
        raise TikTokError(f"Could not reach TikTok: {exc}") from exc
    err = body.get("error") or {}
    if resp.status_code != 200 or err.get("code") not in (None, "ok"):
        raise TikTokError(err.get("message") or "TikTok refused the request.")
    return body.get("data") or {}


def _prepare_title(caption: str) -> str:
    """Truncate to TikTok's 2200 UTF-16-code-unit limit, on a UTF-16 boundary."""
    encoded = caption.encode("utf-16-le")
    limit = MAX_TITLE_UTF16_UNITS * 2
    if len(encoded) <= limit:
        return caption
    return encoded[:limit].decode("utf-16-le", errors="ignore")


def plan_chunks(video_size: int) -> tuple[int, int]:
    """(chunk_size, total_chunk_count) honouring TikTok's 5-64 MB-per-chunk rule.

    A single chunk covering the whole file is always valid when the file is at
    most 64 MB (the common case for a short clip); larger files are split into
    64 MB chunks, with the last one absorbing whatever does not divide evenly
    (TikTok explicitly allows an oversized final chunk for exactly this reason).
    """
    if video_size <= 0:
        raise TikTokError("The clip file is empty.")
    chunk_size = min(MAX_CHUNK, video_size)
    total_chunk_count = max(1, video_size // chunk_size)
    return chunk_size, total_chunk_count


def init_video_post(
    access_token: str,
    video_path: Path,
    title: str,
    privacy_level: str,
    *,
    disable_duet: bool = False,
    disable_comment: bool = False,
    disable_stitch: bool = False,
    is_aigc: bool = False,
) -> str:
    """Start a Direct Post and upload the file. Returns the ``publish_id``.

    ``is_aigc`` marks the post with TikTok's "AI-generated content" label.
    """
    import requests

    video_size = video_path.stat().st_size
    chunk_size, total_chunk_count = plan_chunks(video_size)

    _init_limiter.wait()
    try:
        resp = requests.post(
            INIT_URL,
            headers={"Authorization": f"Bearer {access_token}", "Content-Type": "application/json; charset=UTF-8"},
            json={
                "post_info": {
                    "title": _prepare_title(title),
                    "privacy_level": privacy_level,
                    "disable_duet": disable_duet,
                    "disable_comment": disable_comment,
                    "disable_stitch": disable_stitch,
                    **({"is_aigc": True} if is_aigc else {}),
                },
                "source_info": {
                    "source": "FILE_UPLOAD",
                    "video_size": video_size,
                    "chunk_size": chunk_size,
                    "total_chunk_count": total_chunk_count,
                },
            },
            timeout=REQUEST_TIMEOUT_S,
        )
        body = resp.json()
    except Exception as exc:  # noqa: BLE001
        raise TikTokError(f"Could not reach TikTok: {exc}") from exc
    err = body.get("error") or {}
    if resp.status_code != 200 or err.get("code") not in (None, "ok"):
        raise TikTokError(_friendly_error(err.get("code"), err.get("message")))
    data = body.get("data") or {}
    upload_url, publish_id = data.get("upload_url"), data.get("publish_id")
    if not upload_url or not publish_id:
        raise TikTokError("TikTok did not return an upload URL.")

    _upload_chunks(upload_url, video_path, video_size, chunk_size, total_chunk_count)
    return publish_id


def _upload_chunks(upload_url: str, video_path: Path, video_size: int, chunk_size: int, total_chunk_count: int) -> None:
    import requests

    with open(video_path, "rb") as f:
        for i in range(total_chunk_count):
            first = i * chunk_size
            last = video_size - 1 if i == total_chunk_count - 1 else first + chunk_size - 1
            f.seek(first)
            data = f.read(last - first + 1)
            try:
                resp = requests.put(
                    upload_url,
                    data=data,
                    headers={
                        "Content-Range": f"bytes {first}-{last}/{video_size}",
                        "Content-Length": str(len(data)),
                        "Content-Type": "video/mp4",
                    },
                    timeout=UPLOAD_TIMEOUT_S,
                )
            except Exception as exc:  # noqa: BLE001
                raise TikTokError(f"Uploading the video to TikTok failed: {exc}") from exc
            if resp.status_code not in (200, 201, 206):
                raise TikTokError(f"TikTok rejected part of the upload (HTTP {resp.status_code}).")


def fetch_status(access_token: str, publish_id: str) -> dict:
    import requests

    _status_limiter.wait()
    try:
        resp = requests.post(
            STATUS_URL,
            headers={"Authorization": f"Bearer {access_token}", "Content-Type": "application/json; charset=UTF-8"},
            json={"publish_id": publish_id}, timeout=REQUEST_TIMEOUT_S,
        )
        body = resp.json()
    except Exception as exc:  # noqa: BLE001
        raise TikTokError(f"Could not reach TikTok: {exc}") from exc
    err = body.get("error") or {}
    if resp.status_code != 200 or err.get("code") not in (None, "ok"):
        raise TikTokError(err.get("message") or "TikTok refused the status request.")
    return body.get("data") or {}


def choose_privacy_level(available: list[str], requested: Optional[str]) -> str:
    """The requested level if TikTok allows it for this creator, else the most public allowed one."""
    if requested and requested in available:
        return requested
    for level in PRIVACY_PREFERENCE:
        if level in available:
            return level
    if available:
        return available[0]
    raise TikTokError("TikTok did not offer any privacy level for this account.")


def _friendly_error(code: Optional[str], message: Optional[str]) -> str:
    hints = {
        "unaudited_client_can_only_post_to_private_accounts": (
            "Your TikTok app has not been reviewed by TikTok yet, so it can only post privately. "
            "Choose \"Only me\" as the privacy level, or submit your app for review on developers.tiktok.com."
        ),
        "spam_risk_too_many_posts": "TikTok is rate-limiting this account — wait a bit and try again.",
        "spam_risk_user_banned_from_posting": "This TikTok account is currently restricted from posting.",
        "privacy_level_option_mismatch": "The chosen privacy level is not available for this account.",
        "video_pull_failed": "TikTok could not read the uploaded video file.",
    }
    return hints.get(code or "", message or code or "TikTok refused the request.")
