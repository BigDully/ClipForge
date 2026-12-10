import pytest

from app import selector
from tests.helpers import BORING, HOOK_MONEY, INTRO, OUTRO, make_transcript


def _story():
    sentences = INTRO + BORING * 4 + HOOK_MONEY + BORING * 4 + OUTRO
    tr = make_transcript(sentences)
    # locate the hook region in time
    first = next(s for s in tr["segments"] if s["text"] == HOOK_MONEY[0])
    last = next(s for s in tr["segments"] if s["text"] == HOOK_MONEY[-1])
    return tr, first["start"], last["end"]


def _assert_valid(clips, num):
    assert 1 <= len(clips) <= num
    for a, b in zip(clips, clips[1:]):
        assert a["end"] <= b["start"] + 1e-6, "clips must be chronological and non-overlapping"
    for c in clips:
        assert c["end"] > c["start"]
        assert c["title"]
        assert 0.0 <= c["score"] <= 100.0


def test_prefers_the_hooky_segment_over_intro_filler_and_outro():
    tr, hook_start, hook_end = _story()
    clips = selector.select_clips(tr, num_clips=1, clip_length=30)
    _assert_valid(clips, 1)
    c = clips[0]
    overlap = min(c["end"], hook_end) - max(c["start"], hook_start)
    assert overlap >= 0.6 * (c["end"] - c["start"]), f"picked {c} outside hook region {hook_start}-{hook_end}"


def test_adaptive_mode_windows_are_sentence_aligned():
    tr, _, _ = _story()
    clips = selector.select_clips(tr, num_clips=2)
    _assert_valid(clips, 2)
    starts = [s["start"] for s in tr["segments"]]
    ends = [s["end"] for s in tr["segments"]]
    for c in clips:
        assert min(abs(c["start"] - t) for t in starts) < 0.3
        assert min(abs(c["end"] - t) for t in ends) < 0.3


def test_exact_length_is_exact():
    tr, _, _ = _story()
    clips = selector.select_clips(tr, num_clips=4, clip_length=25)
    _assert_valid(clips, 4)
    for c in clips:
        assert c["end"] - c["start"] == pytest.approx(25.0, abs=0.02)


def test_returns_requested_count_when_the_video_is_long_enough():
    tr = make_transcript((HOOK_MONEY + BORING) * 12)
    clips = selector.select_clips(tr, num_clips=5, clip_length=30)
    assert len(clips) == 5
    _assert_valid(clips, 5)


def test_scores_reward_hooks_and_penalise_filler():
    hooky = selector._build_units(make_transcript(HOOK_MONEY))
    dull = selector._build_units(make_transcript(BORING * 3))
    hs, _ = selector._score_window(hooky, 0, len(hooky) - 1, hooky[0].start, hooky[-1].end, 30, 1000)
    ds, _ = selector._score_window(dull, 0, len(dull) - 1, dull[0].start, dull[-1].end, 30, 1000)
    assert hs > ds + 15


def test_intro_and_outro_chatter_is_penalised():
    units = selector._build_units(make_transcript(OUTRO))
    s, _ = selector._score_window(units, 0, len(units) - 1, units[0].start, units[-1].end, 30, 1000)
    clean = selector._build_units(make_transcript(HOOK_MONEY))
    c, _ = selector._score_window(clean, 0, len(clean) - 1, clean[0].start, clean[-1].end, 30, 1000)
    assert c > s


def test_diversity_avoids_two_clips_about_the_same_thing():
    topic_a = [f"The engine torque curve and the gearbox ratio decide how the car accelerates {k}." for k in range(8)]
    topic_b = [f"Sourdough starter needs flour and water and patience before the bread rises properly {k}." for k in range(8)]
    tr = make_transcript(topic_a + BORING * 5 + topic_a + BORING * 5 + topic_b)
    clips = selector.select_clips(tr, num_clips=2, clip_length=25)
    texts = [" ".join(s["text"] for s in tr["segments"] if s["start"] >= c["start"] and s["end"] <= c["end"] + 0.5) for c in clips]
    assert len(clips) == 2
    kinds = {"car" if "engine" in t else "bread" if "Sourdough" in t else "other" for t in texts}
    assert len(kinds) == 2, f"expected two different topics, got {kinds}"


def test_works_with_segments_only_no_word_timestamps():
    tr = make_transcript(HOOK_MONEY * 4)
    tr["words"] = []
    clips = selector.select_clips(tr, num_clips=2, clip_length=20)
    _assert_valid(clips, 2)


def test_empty_and_transcriptless_inputs_never_crash():
    assert selector.select_clips({}, 3) == []
    assert selector.select_clips({"segments": [], "duration": 0}, 3) == []
    even = selector.select_clips({"segments": [], "duration": 200.0}, 3)
    assert 1 <= len(even) <= 3


def test_urdu_and_hindi_sentence_terminators_split_units():
    words = [
        {"word": "یہ", "start": 0.0, "end": 0.3}, {"word": "پہلا۔", "start": 0.3, "end": 0.6},
        {"word": "یہ", "start": 0.7, "end": 1.0}, {"word": "دوسرا।", "start": 1.0, "end": 1.4},
    ]
    units = selector._build_units({"words": words, "segments": []})
    assert len(units) == 2


@pytest.mark.parametrize(
    "text,expected",
    [
        ("So um, why do most people never save any money at all? Because reasons.",
         "Why do most people never save any money"),
        ("", "Clip"),
        ("and the", "Clip"),
        ("The fix takes 5 minutes and changed everything for me last year in a big way",
         "The fix takes 5 minutes and changed everything"),
    ],
)
def test_titles(text, expected):
    assert selector._derive_title(text) == expected
