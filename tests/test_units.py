"""Small, dependency-free unit tests: ffmpeg lookup, downloader options, runner."""

import sys
import time

import pytest

from app import clipper, downloader, ffmpeg_bin
from app.models import ClipGenerationError, InvalidVideoURLError


# --------------------------------------------------------------------------- #
# ffmpeg lookup
# --------------------------------------------------------------------------- #
def test_ffmpeg_env_override_wins(tmp_path, monkeypatch):
    fake = tmp_path / "my-ffmpeg"
    fake.write_text("")
    monkeypatch.setenv("CLIPFORGE_FFMPEG", str(fake))
    ffmpeg_bin.ffmpeg_exe.cache_clear()
    try:
        assert ffmpeg_bin.ffmpeg_exe() == str(fake)
    finally:
        monkeypatch.delenv("CLIPFORGE_FFMPEG")
        ffmpeg_bin.ffmpeg_exe.cache_clear()


def test_ffmpeg_missing_env_path_is_ignored(monkeypatch):
    monkeypatch.setenv("CLIPFORGE_FFMPEG", "/definitely/not/here")
    ffmpeg_bin.ffmpeg_exe.cache_clear()
    try:
        assert ffmpeg_bin.ffmpeg_exe() != "/definitely/not/here"
    finally:
        monkeypatch.delenv("CLIPFORGE_FFMPEG")
        ffmpeg_bin.ffmpeg_exe.cache_clear()


# --------------------------------------------------------------------------- #
# Downloader
# --------------------------------------------------------------------------- #
def test_max_height_precedence(monkeypatch):
    monkeypatch.delenv("CLIPFORGE_MAX_HEIGHT", raising=False)
    assert downloader.resolve_max_height(None) == downloader.DEFAULT_MAX_HEIGHT
    assert downloader.resolve_max_height(2160) == 2160
    monkeypatch.setenv("CLIPFORGE_MAX_HEIGHT", "1080")
    assert downloader.resolve_max_height(None) == 1080
    assert downloader.resolve_max_height(720) == 720          # request beats env
    monkeypatch.setenv("CLIPFORGE_MAX_HEIGHT", "banana")
    assert downloader.resolve_max_height(None) == downloader.DEFAULT_MAX_HEIGHT
    assert downloader.resolve_max_height(99999) == downloader.DEFAULT_MAX_HEIGHT


def test_format_string_caps_the_height():
    assert downloader.build_format(1440) == (
        "bestvideo[height<=1440]+bestaudio/best[height<=1440]/best"
    )


def test_download_rejects_non_http_urls():
    with pytest.raises(InvalidVideoURLError):
        downloader.download_video("ytsearch:something")


def test_download_passes_the_requested_quality(monkeypatch):
    seen = {}

    class FakeYDL:
        def __init__(self, opts):
            seen["format"] = opts["format"]

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def download(self, urls):
            raise RuntimeError("stop here")

    monkeypatch.setattr(downloader.yt_dlp, "YoutubeDL", FakeYDL)
    with pytest.raises(InvalidVideoURLError):
        downloader.download_video("https://example.com/v", max_height=720)
    assert "height<=720" in seen["format"]


def test_cancelling_a_download_stops_immediately_without_fallback_attempts(monkeypatch):
    attempts = []

    class FakeYDL:
        def __init__(self, opts):
            self.hook = opts["progress_hooks"][0]
            attempts.append(opts)

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def download(self, urls):
            self.hook({"status": "downloading", "downloaded_bytes": 1, "total_bytes": 10})

    def hook(d):
        raise downloader.DownloadCancelled()

    monkeypatch.setattr(downloader.yt_dlp, "YoutubeDL", FakeYDL)
    with pytest.raises(downloader.DownloadCancelled):
        downloader.download_video("https://example.com/v", progress_hook=hook)
    assert len(attempts) == 1, "cancel must not retry with other clients / browser cookies"


# --------------------------------------------------------------------------- #
# Cancellable ffmpeg runner
# --------------------------------------------------------------------------- #
def test_runner_returns_output(tmp_path):
    proc = clipper._run_ffmpeg([sys.executable, "-c", "print('hi')"], tmp_path, cancel=None)
    assert proc.returncode == 0 and proc.stdout.strip() == "hi"


def test_runner_kills_the_process_on_cancel(tmp_path):
    flag = {"stop": False}
    started = time.monotonic()

    def cancel():
        flag["stop"] = time.monotonic() - started > 0.6
        return flag["stop"]

    with pytest.raises(ClipGenerationError, match="Cancelled"):
        clipper._run_ffmpeg([sys.executable, "-c", "import time; time.sleep(60)"], tmp_path, cancel=cancel)
    assert time.monotonic() - started < 10


def test_encode_args_reject_bad_env(monkeypatch):
    monkeypatch.setenv("CLIPFORGE_CRF", "99; rm -rf /")
    monkeypatch.setenv("CLIPFORGE_PRESET", "nope")
    args = clipper._encode_args()
    assert args[args.index("-crf") + 1] == "18"
    assert args[args.index("-preset") + 1] == "fast"
    monkeypatch.setenv("CLIPFORGE_CRF", "23")
    assert clipper._encode_args()[clipper._encode_args().index("-crf") + 1] == "23"
