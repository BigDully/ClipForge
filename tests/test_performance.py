"""Encoder choice + fallback, loudness, download preferences, batched transcription."""

import shutil
import uuid
from types import SimpleNamespace

import pytest

from app import captions, clipper, downloader, encoders, transcriber
from app.ffmpeg_bin import ffmpeg_exe
from app.models import AspectRatio, FitMode, GenerateRequest
from app.paths import CLIPS_DIR, TRANSCRIPTS_DIR


@pytest.fixture(autouse=True)
def reset_encoder_state():
    encoders._hardware_disabled = False
    yield
    encoders._hardware_disabled = False


# --------------------------------------------------------------------------- #
# Encoders
# --------------------------------------------------------------------------- #
def _arg(args, flag):
    return args[args.index(flag) + 1]


def test_cpu_and_nvenc_arguments(monkeypatch):
    for name in ("CLIPFORGE_CRF", "CLIPFORGE_PRESET", "CLIPFORGE_NVENC_CQ"):
        monkeypatch.delenv(name, raising=False)
    cpu = encoders.video_args(False)
    assert _arg(cpu, "-c:v") == "libx264" and _arg(cpu, "-crf") == "18" and _arg(cpu, "-preset") == "fast"
    gpu = encoders.video_args(True)
    assert _arg(gpu, "-c:v") == "h264_nvenc" and _arg(gpu, "-cq") == "26"   # measured equivalent of CRF 18
    monkeypatch.setenv("CLIPFORGE_CRF", "20")
    assert _arg(encoders.video_args(True), "-cq") == "28"
    monkeypatch.setenv("CLIPFORGE_NVENC_CQ", "30")
    assert _arg(encoders.video_args(True), "-cq") == "30"
    monkeypatch.setenv("CLIPFORGE_NVENC_CQ", "abc")
    assert _arg(encoders.video_args(True), "-cq") == "28"


def test_encoder_mode_selection(monkeypatch):
    monkeypatch.setenv("CLIPFORGE_ENCODER", "cpu")
    assert encoders.use_hardware() is False
    monkeypatch.setenv("CLIPFORGE_ENCODER", "nvenc")
    assert encoders.use_hardware() is True
    monkeypatch.setenv("CLIPFORGE_ENCODER", "garbage")
    assert encoders.mode() == "auto"
    monkeypatch.setattr(encoders, "nvenc_works", lambda: False)
    assert encoders.use_hardware() is False
    monkeypatch.setattr(encoders, "nvenc_works", lambda: True)
    assert encoders.use_hardware() is True
    encoders.disable_hardware("test")
    assert encoders.use_hardware() is False and encoders.mode() == "auto"


def _render(source, *, normalize=True, seconds=3.0):
    clip_id = uuid.uuid4().hex
    out = CLIPS_DIR / clip_id
    out.mkdir(parents=True)
    ass = out / "0.ass"
    captions.build_ass(words=[], style_preset="bold_white", video_w=1080, video_h=1920, out_path=ass, clip_start=0.0)
    opts = clipper.ClipOptions(aspect_ratio=AspectRatio.NINE_16, fit_mode=FitMode.CROP, ass_path=ass,
                               clip_id=clip_id, index=0, normalize_audio=normalize)
    clipper.generate_clip(source, 1.0, 1.0 + seconds, opts)
    return out, out / "0.mp4"


def test_a_failing_hardware_encode_is_redone_on_the_cpu_and_hardware_is_disabled(sample_video, monkeypatch):
    monkeypatch.setattr(encoders, "use_hardware", lambda: not encoders._hardware_disabled)
    real = clipper._encode_args
    monkeypatch.setattr(
        clipper, "_encode_args",
        lambda hardware=False: ["-c:v", "no_such_encoder_xyz", "-c:a", "aac"] if hardware else real(False),
    )
    out, mp4 = _render(sample_video)
    try:
        assert mp4.exists() and mp4.stat().st_size > 0
        assert encoders._hardware_disabled is True
    finally:
        shutil.rmtree(out, ignore_errors=True)


def test_hardware_encoding_produces_a_valid_clip_when_available(sample_video, monkeypatch):
    if not encoders.nvenc_works():
        pytest.skip("no NVENC on this machine")
    monkeypatch.setenv("CLIPFORGE_ENCODER", "nvenc")
    out, mp4 = _render(sample_video)
    try:
        assert mp4.stat().st_size > 0 and encoders._hardware_disabled is False
    finally:
        shutil.rmtree(out, ignore_errors=True)


# --------------------------------------------------------------------------- #
# Loudness
# --------------------------------------------------------------------------- #
def test_loudness_filter_maths():
    assert clipper._loudness_filter({"input_i": "-28.7"}).startswith("volume=14.70dB")
    assert clipper._loudness_filter({"input_i": "-14.2"}) == ""            # already there
    assert clipper._loudness_filter({"input_i": "-10.0"}).startswith("volume=-4.00dB")
    assert clipper._loudness_filter({"input_i": "-55"}).startswith("volume=18.00dB")   # capped gain
    assert "alimiter" in clipper._loudness_filter({"input_i": "-30"})


def test_measure_loudness_finds_the_tone_and_ignores_silence_and_missing_audio(sample_video, tmp_path):
    measured = clipper._measure_loudness(str(sample_video), 1.0, 3.0)
    assert measured and -30 < float(measured["input_i"]) < -10
    silent = tmp_path / "silent.mp4"
    import subprocess
    subprocess.run([ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "lavfi", "-i", "anullsrc=r=44100:cl=mono",
                    "-f", "lavfi", "-i", "color=c=black:s=64x64:d=2", "-t", "2", "-c:v", "libx264", "-c:a", "aac", str(silent)], check=True)
    assert clipper._measure_loudness(str(silent), 0.0, 2.0) is None
    assert clipper._measure_loudness(str(sample_video.with_name("missing.mp4")), 0.0, 2.0) is None


def test_rendered_audio_lands_on_the_short_form_loudness_target(sample_video):
    before = float(clipper._measure_loudness(str(sample_video), 1.0, 3.0)["input_i"])
    out, mp4 = _render(sample_video, normalize=True)
    out2, mp4_off = _render(sample_video, normalize=False)
    try:
        on = float(clipper._measure_loudness(str(mp4), 0.0, 3.0)["input_i"])
        off = float(clipper._measure_loudness(str(mp4_off), 0.0, 3.0)["input_i"])
        assert on == pytest.approx(-14.0, abs=1.5)
        assert off == pytest.approx(before, abs=1.5)      # untouched when disabled
    finally:
        shutil.rmtree(out, ignore_errors=True)
        shutil.rmtree(out2, ignore_errors=True)


def test_new_request_options_default_on():
    req = GenerateRequest(video_url="https://example.com/v")
    assert req.auto_reframe is True and req.normalize_audio is True


# --------------------------------------------------------------------------- #
# Downloader preferences
# --------------------------------------------------------------------------- #
def test_download_prefers_h264_and_passes_the_js_runtime(monkeypatch):
    seen = {}

    class FakeYDL:
        def __init__(self, opts):
            seen.update(opts)

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def download(self, urls):
            raise RuntimeError("stop")

    monkeypatch.setattr(downloader.yt_dlp, "YoutubeDL", FakeYDL)
    monkeypatch.setattr(downloader.shutil, "which", lambda name: "/bin/node" if name == "node" else None)
    with pytest.raises(Exception):
        downloader.download_video("https://example.com/v")
    assert seen["format_sort"] == ["res", "fps", "vcodec:h264"]
    assert seen["js_runtimes"] == {"node": {"path": "/bin/node"}}


def test_js_runtime_options_empty_when_none_installed(monkeypatch):
    monkeypatch.setattr(downloader.shutil, "which", lambda name: None)
    assert downloader.js_runtime_options() == {}


# --------------------------------------------------------------------------- #
# Batched transcription
# --------------------------------------------------------------------------- #
def test_batch_size_follows_gpu_memory(monkeypatch):
    monkeypatch.delenv("CLIPFORGE_WHISPER_BATCH", raising=False)
    for vram, expected in ((32.0, 16), (12.0, 8), (6.0, 4), (None, 4)):
        monkeypatch.setattr(transcriber, "_gpu_vram_gb", lambda v=vram: v)
        assert transcriber._batch_size("cuda") == expected
    assert transcriber._batch_size("cpu") == 0
    monkeypatch.setenv("CLIPFORGE_WHISPER_BATCH", "0")
    assert transcriber._batch_size("cuda") == 0
    monkeypatch.setenv("CLIPFORGE_WHISPER_BATCH", "5")
    assert transcriber._batch_size("cpu") == 5


def test_whisper_model_can_be_forced(monkeypatch):
    monkeypatch.setenv("CLIPFORGE_WHISPER_MODEL", "turbo")
    assert transcriber._pick_model_size("cuda") == "turbo" and transcriber._pick_model_size("cpu") == "turbo"


class _Word(SimpleNamespace):
    pass


def _segments():
    words = [_Word(word=" Hello", start=0.0, end=0.4), _Word(word=" world.", start=0.5, end=0.9)]
    yield SimpleNamespace(id=0, start=0.0, end=1.0, text=" Hello world.", words=words)


class _FakeModel:
    def __init__(self):
        self.calls = 0

    def transcribe(self, path, **kwargs):
        self.calls += 1
        assert kwargs["vad_filter"] is True and kwargs["word_timestamps"] is True
        return _segments(), SimpleNamespace(language="en", duration=1.0)


def test_batched_transcription_falls_back_to_standard_mode_on_error(monkeypatch, tmp_path):
    fake = _FakeModel()

    class ExplodingPipeline:
        def __init__(self, model):
            pass

        def transcribe(self, path, **kwargs):
            assert kwargs["batch_size"] == 16 and kwargs["without_timestamps"] is False
            raise RuntimeError("CUDA out of memory")

    import faster_whisper
    monkeypatch.setattr(faster_whisper, "BatchedInferencePipeline", ExplodingPipeline)
    monkeypatch.setattr(transcriber, "_models", {"cuda": fake})
    monkeypatch.setattr(transcriber, "_pipelines", {})
    monkeypatch.setattr(transcriber, "load_model", lambda device="auto": fake)
    monkeypatch.setattr(transcriber, "_batch_size", lambda device: 16)
    monkeypatch.setattr(transcriber.threading, "Thread", transcriber.threading.Thread)
    name = "unit_" + uuid.uuid4().hex[:8]
    try:
        result = transcriber.transcribe_video(tmp_path / "x.wav", name, device="cuda")
    finally:
        (TRANSCRIPTS_DIR / f"{name}.json").unlink(missing_ok=True)
    assert fake.calls == 1                                   # standard mode ran after the batched failure
    assert [w["word"] for w in result["words"]] == ["Hello", "world."]
    assert result["language"] == "en" and result["segments"][0]["text"] == "Hello world."


def test_batched_mode_is_used_first_when_it_works(monkeypatch, tmp_path):
    fake = _FakeModel()
    seen = {}

    class GoodPipeline:
        def __init__(self, model):
            pass

        def transcribe(self, path, **kwargs):
            seen.update(kwargs)
            return _segments(), SimpleNamespace(language="fr", duration=1.0)

    import faster_whisper
    monkeypatch.setattr(faster_whisper, "BatchedInferencePipeline", GoodPipeline)
    monkeypatch.setattr(transcriber, "_models", {"cuda": fake})
    monkeypatch.setattr(transcriber, "_pipelines", {})
    monkeypatch.setattr(transcriber, "load_model", lambda device="auto": fake)
    monkeypatch.setattr(transcriber, "_batch_size", lambda device: 8)
    name = "unit_" + uuid.uuid4().hex[:8]
    try:
        result = transcriber.transcribe_video(tmp_path / "x.wav", name, device="cuda", language="fr")
    finally:
        (TRANSCRIPTS_DIR / f"{name}.json").unlink(missing_ok=True)
    assert fake.calls == 0 and result["language"] == "fr"
    assert seen["batch_size"] == 8 and seen["language"] == "fr" and seen["word_timestamps"] is True
