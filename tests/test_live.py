"""Live mode: channel parsing, quality choice, hype-driven selection, facecam, descriptions, voices."""

import numpy as np
import pytest

from app import describe, facecam, live, selector, voices
from app.clipper import ClipOptions, _build_crop_filter_complex
from app.models import AspectRatio, FitMode, GenerateRequest


# -- channel parsing ----------------------------------------------------------
@pytest.mark.parametrize("text,platform,expected", [
    ("https://www.twitch.tv/KaiCenat", None, ("twitch", "kaicenat")),
    ("twitch.tv/zerator/", None, ("twitch", "zerator")),
    ("https://kick.com/xqc", None, ("kick", "xqc")),
    ("kick:adinross", None, ("kick", "adinross")),
    ("@kamet0", "twitch", ("twitch", "kamet0")),
    ("xqc", "kick", ("kick", "xqc")),
])
def test_parse_channel(text, platform, expected):
    assert live.parse_channel(text, platform) == expected


def test_parse_channel_rejects_garbage():
    with pytest.raises(ValueError):
        live.parse_channel("https://youtube.com/watch?v=abc def", None)


def test_pick_quality():
    names = ["audio_only", "160p30", "360p30", "720p60", "1080p60", "1280p60_portrait", "852p30_portrait", "best", "worst"]
    assert live.pick_quality(names, 1080, prefer_portrait=True) == "1280p60_portrait"
    assert live.pick_quality(names, 1080, prefer_portrait=False) == "1080p60"
    assert live.pick_quality(names, 720, prefer_portrait=False) == "720p60"
    assert live.pick_quality(["best"], 1080, prefer_portrait=False) == "best"


# -- hype in the selector -----------------------------------------------------
def _transcript(n_sentences=60, gap=5.0):
    words, t = [], 0.0
    for k in range(n_sentences):
        for w in f"this is sentence number {k} okay.".split():
            words.append({"word": w, "start": t, "end": t + 0.3})
            t += 0.35
        t += gap - 2.0
    return {"words": words, "duration": t, "segments": []}


def test_hype_pulls_clip_to_peak():
    tr = _transcript()
    n = int(tr["duration"]) + 1
    hype = [0.05] * n
    for k in range(200, 206):
        hype[k] = 1.0
    out = selector.select_clips(tr, 1, None, hype=hype)
    assert out and out[0]["start"] <= 203 <= out[0]["end"]
    assert "chat" in out[0]["reason"]


def test_hype_finds_moment_without_speech():
    tr = {"words": [], "segments": [], "duration": 300.0}
    hype = [0.0] * 300
    for k in range(150, 156):
        hype[k] = 0.9
    out = selector.select_clips(tr, 1, None, hype=hype)
    assert out and out[0]["start"] < 152 < out[0]["end"]


def test_hype_respects_avoid_ranges():
    tr = _transcript()
    n = int(tr["duration"]) + 1
    hype = [0.05] * n
    for k in range(200, 206):
        hype[k] = 1.0
    out = selector.select_clips(tr, 1, None, avoid=[(150.0, 260.0)], hype=hype)
    assert all(c["end"] <= 150.0 or c["start"] >= 260.0 for c in out)


# -- facecam ------------------------------------------------------------------
def test_choose_cam_finds_stable_small_face():
    faces = [(0.07, 0.48, 0.027, 0.05)] * 20 + [(0.5, 0.3, 0.05, 0.09), (0.6, 0.5, 0.04, 0.07)]
    region = facecam.choose_cam(faces, 24)
    assert region is not None
    x, y, w, h = region
    assert x <= 0.07 and x + w >= 0.097 and 0 <= y and y + h <= 1


def test_choose_cam_ignores_moving_and_big_faces():
    moving = [(0.1 + k * 0.03, 0.4, 0.03, 0.05) for k in range(20)]
    assert facecam.choose_cam(moving, 20) is None
    big = [(0.3, 0.2, 0.3, 0.5)] * 20
    assert facecam.choose_cam(big, 20) is None


def test_fit_band_keeps_band_shape():
    x, y, w, h = facecam.fit_band([0.0, 0.4, 0.2, 0.2])
    assert abs((w * 16 / 9) / h - facecam.TOP_ASPECT) < 0.01


def test_stream_layout_filter(tmp_path):
    opts = ClipOptions(aspect_ratio=AspectRatio("9:16"), fit_mode=FitMode.CROP, ass_path=tmp_path / "0.ass",
                       clip_id="x", index=0, stream_layout=[0.02, 0.4, 0.17, 0.2])
    fc = _build_crop_filter_complex(1080, 1920, opts, tmp_path)
    assert "vstack=inputs=2[v0]" in fc and "scale=1080:730" in fc and "scale=1080:1190" in fc


# -- descriptions --------------------------------------------------------------
def test_description_fallback(monkeypatch):
    monkeypatch.setattr(describe, "_with_llm", lambda *a, **k: None)
    out = describe.describe_clip(streamer="KaiCenat", platform="twitch", category="Grand Theft Auto VI",
                                 stream_title="GTA 6", language="en", title="Is that Justin Bieber",
                                 text="is that justin bieber bro bieber", reason="chat & stream went wild")
    assert "#kaicenat" in out and "#grandtheftautovi" in out and "#twitch" in out
    assert "KaiCenat" in out and len(out.splitlines()) >= 3


def test_hashtags_french():
    tags = describe.hashtags("Kamet0", "twitch", "Grand Theft Auto VI", "fr", "")
    assert "#kamet0" in tags and "#pourtoi" in tags and len(tags) <= 10


# -- voices ----------------------------------------------------------------------
def test_voice_profile_picks_dominant_voice():
    rng = np.random.default_rng(0)
    streamer = rng.normal(size=256); streamer /= np.linalg.norm(streamer)

    def near(v, noise):
        e = v + rng.normal(scale=noise, size=v.size)
        return e / np.linalg.norm(e)

    embs = [near(streamer, 0.04) for _ in range(12)]
    others = [rng.normal(size=256) for _ in range(5)]
    embs += [o / np.linalg.norm(o) for o in others]
    prof = voices.VoiceProfile()
    prof.update(embs, [3.0] * len(embs))
    assert float(prof.centroid @ streamer) > 0.9


def test_stretches_split_on_pauses():
    words = [{"word": "a", "start": 0, "end": 0.3}, {"word": "b", "start": 0.35, "end": 0.6},
             {"word": "c", "start": 2.0, "end": 2.3}]
    assert voices._stretches(words) == [[0, 1], [2]]


def test_generate_request_accepts_live_fields():
    req = GenerateRequest(upload_id="0" * 32, hype=[0.1, 0.2], avoid_ranges=[[1, 2]], min_score=50,
                          stream_layout=[0, 0.4, 0.2, 0.2], voice_profile="abc")
    assert req.min_score == 50 and req.voice_profile == "abc"
