import subprocess

import pytest

from app import fonts, main as app_main
from app import tiktok as tiktok_module
from app.ffmpeg_bin import ffmpeg_exe


@pytest.fixture(autouse=True)
def no_real_llm(monkeypatch):
    """Tests never talk to a real local LLM (slow, non-deterministic): word cues only."""
    monkeypatch.setenv("CLIPFORGE_SPONSOR_LLM", "off")


@pytest.fixture(autouse=True)
def isolated_tiktok_config(tmp_path, monkeypatch):
    """Every test gets its own empty TikTok config (no app, no account) in a temp dir.

    Without this, a test file that forgets to mock ``app.tiktok`` would read/write the
    developer's REAL config/tiktok_*.json - or worse, on a machine with a real account
    connected, make a real API call. Autouse + session-independent so this can never
    depend on which test file happens to run first.
    """
    monkeypatch.setattr(tiktok_module, "TIKTOK_APP_FILE", tmp_path / "tiktok_app.json")
    monkeypatch.setattr(tiktok_module, "TIKTOK_ACCOUNT_FILE", tmp_path / "tiktok_account.json")
    monkeypatch.delenv("CLIPFORGE_TIKTOK_CLIENT_KEY", raising=False)
    monkeypatch.delenv("CLIPFORGE_TIKTOK_CLIENT_SECRET", raising=False)


@pytest.fixture(scope="session")
def client():
    """App client with the heavy startup work (Whisper load, font download) stubbed."""
    from fastapi.testclient import TestClient

    mp = pytest.MonkeyPatch()
    mp.setattr(app_main, "_load_model_background", lambda: None)
    mp.setattr(fonts, "ensure_fonts", lambda: None)
    # The Host check only accepts localhost, exactly like a real browser session.
    with TestClient(app_main.app, base_url="http://localhost") as c:
        yield c
    mp.undo()


@pytest.fixture(scope="session")
def sample_video(tmp_path_factory):
    """A 32 s 1280x720 test clip with a video and an audio stream."""
    out = tmp_path_factory.mktemp("media") / "sample.mp4"
    cmd = [
        ffmpeg_exe(), "-y",
        "-f", "lavfi", "-i", "testsrc=size=1280x720:rate=25",
        "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=44100",
        "-t", "32", "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
        "-c:a", "aac", str(out),
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True)
    except FileNotFoundError:
        pytest.skip("ffmpeg is not available")
    if proc.returncode != 0:
        pytest.skip(f"could not create a sample video: {proc.stderr[-300:]}")
    return out
