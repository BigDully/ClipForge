"""Sponsor / promotion detection and its use by the clip selector."""

import pytest

from app import commercial, selector
from tests.helpers import BORING, HOOK_MONEY, make_transcript

EN_READ = [
    "Before we continue, a quick word from our sponsor.",
    "This video is sponsored by Nordvpn and honestly it is the one I actually use every single day.",
    "It encrypts your traffic and hides your location whenever you connect to public wifi.",
    "Right now you can get a free trial and 30% off a two year plan.",
    "Use code Alex at checkout, the link is in the description below.",
    "Anyway, back to the video.",
]
FR_READ = [
    "Petite pause, un petit mot sur le sponsor de cette vidéo.",
    "Cette vidéo est sponsorisée par Surfshark, un VPN que j'utilise depuis des années.",
    "Il protège ta connexion quand tu te connectes à un wifi public.",
    "Avec le code ALEX tu as trois mois offerts, le lien est en description.",
    "Bref, revenons à la vidéo.",
]


def _span(tr, sentences):
    """(start, end) of the given sentences inside a transcript built from plain sentences."""
    first = next(s for s in tr["segments"] if s["text"] == sentences[0])
    last = next(s for s in tr["segments"] if s["text"] == sentences[-1])
    return first["start"], last["end"]


def _covers(passages, a, b, ratio=0.85):
    """Do the detected passages cover at least ``ratio`` of [a, b]?"""
    covered = sum(max(0.0, min(p["end"], b) - max(p["start"], a)) for p in passages)
    return covered >= ratio * (b - a)


def _overlap(passages, a, b):
    return sum(max(0.0, min(p["end"], b) - max(p["start"], a)) for p in passages)


@pytest.mark.parametrize("read", [EN_READ, FR_READ], ids=["english", "french"])
def test_a_sponsor_read_is_found_and_the_content_around_it_is_not(read):
    tr = make_transcript(HOOK_MONEY + BORING * 2 + read + HOOK_MONEY + BORING * 2)
    a, b = _span(tr, read)
    passages = commercial.detect(tr)
    assert passages and all(p["kind"] == "sponsor" for p in passages)
    assert _covers(passages, a, b)
    before_end = next(s for s in tr["segments"] if s["text"] == read[0])["start"]
    assert _overlap(passages, 0, before_end - 4) == 0, "content before the read must stay clean"
    after = next(s for s in tr["segments"] if s["text"] == read[-1])["end"]
    assert _overlap(passages, after + 4, tr["duration"]) == 0, "content after the read must stay clean"


@pytest.mark.parametrize("sentences", [
    ["Este video está patrocinado por Skillshare.", "Usa el código ALEX para una prueba gratuita.", "El enlace está en la descripción."],
    ["Dieses Video wird gesponsert von Audible.", "Mit dem Code ALEX bekommst du 30 Tage gratis testen.", "Der Link in der Beschreibung."],
    ["Este vídeo é patrocinado pela Hostinger.", "Use o código ALEX e ganhe 20% off.", "O link na descrição."],
    ["Questo video è sponsorizzato da NordVPN.", "Usa il codice ALEX per uno sconto del 30%.", "Il link in descrizione."],
], ids=["spanish", "german", "portuguese", "italian"])
def test_other_languages(sentences):
    tr = make_transcript(HOOK_MONEY + sentences + HOOK_MONEY)
    a, b = _span(tr, sentences)
    assert _covers(commercial.detect(tr), a, b, ratio=0.7)


def test_clean_content_has_no_passages():
    assert commercial.detect(make_transcript(HOOK_MONEY * 4 + BORING * 6)) == []


@pytest.mark.parametrize("text", [
    "We use code review and use code generation all the time in this project.",
    "About 50% of the people we asked said the sponsor of the team was a bank.",
    "La publicité en ligne représente une grande part du marché, et on s'inscrit rarement.",
    "You can find the link to the paper in the references section of the article.",
])
def test_ordinary_sentences_never_form_a_passage_on_their_own(text):
    tr = make_transcript(HOOK_MONEY + [text] + HOOK_MONEY)
    assert commercial.detect(tr) == []


def test_a_lone_subscribe_reminder_is_a_short_promo_passage():
    plug = "Don't forget to subscribe and hit the notification bell."
    tr = make_transcript(HOOK_MONEY + [plug] + HOOK_MONEY)
    passages = commercial.detect(tr)
    a, b = _span(tr, [plug])
    assert len(passages) == 1 and passages[0]["kind"] == "promo"
    assert _covers(passages, a, b) and passages[0]["end"] - passages[0]["start"] < 15


def test_a_disclosure_without_a_closing_call_to_action_still_covers_a_stretch_of_the_read():
    read = ["This episode is brought to you by Squarespace.", "They make it easy to build a website."] + BORING
    tr = make_transcript(HOOK_MONEY + read + HOOK_MONEY)
    passages = commercial.detect(tr)
    assert passages and passages[0]["end"] - passages[0]["start"] >= commercial.DISCLOSURE_DEFAULT * 0.8


def test_two_separate_reads_stay_separate():
    tr = make_transcript(EN_READ + HOOK_MONEY * 8 + FR_READ)
    assert len(commercial.detect(tr)) == 2


def test_empty_and_wordless_transcripts_are_safe():
    assert commercial.detect({}) == []
    assert commercial.detect({"segments": [], "words": [], "duration": 10}) == []


def test_passages_are_json_friendly_and_ordered():
    tr = make_transcript(EN_READ + HOOK_MONEY * 8 + FR_READ)
    passages = commercial.detect(tr)
    assert [p["start"] for p in passages] == sorted(p["start"] for p in passages)
    for p in passages:
        assert set(p) == {"start", "end", "kind", "score", "cues"} and p["end"] > p["start"]
        assert isinstance(p["cues"], list)


# --------------------------------------------------------------------------- #
# The selector honours the passages
# --------------------------------------------------------------------------- #
def _story():
    tr = make_transcript(HOOK_MONEY * 3 + EN_READ + HOOK_MONEY * 3)
    return tr, commercial.detect(tr)


@pytest.mark.parametrize("kwargs", [dict(clip_length=20), dict()], ids=["fixed-length", "adaptive"])
def test_no_clip_touches_a_sponsor_read(kwargs):
    tr, passages = _story()
    avoid = [(p["start"], p["end"]) for p in passages]
    clips = selector.select_clips(tr, num_clips=4, avoid=avoid, **kwargs)
    assert clips
    for c in clips:
        assert all(min(c["end"], b) - max(c["start"], a) <= 1.0 for a, b in avoid), c


def test_without_avoidance_the_read_can_be_clipped():
    """Sanity check of the test itself: the read really is clip material unless we avoid it."""
    tr, passages = _story()
    a, b = passages[0]["start"], passages[0]["end"]
    clips = selector.select_clips(tr, num_clips=12, clip_length=20)
    assert any(min(c["end"], b) - max(c["start"], a) > 5 for c in clips)


def test_clips_may_start_right_after_and_stop_right_before_an_ad():
    """Candidate windows hug the ad: some end where it starts, some start where it ends."""
    tr, passages = _story()
    a, b = passages[0]["start"], passages[0]["end"]
    units = selector._build_units(tr)
    selector._block_units(units, [(a, b)])
    candidates = selector._adaptive_candidates(units, 25.0, tr["duration"])
    assert any(a - 6 <= c.end <= a + 0.5 for c in candidates), "a clip should be able to end just before the ad"
    assert any(b - 0.5 <= c.start <= b + 6 for c in candidates), "a clip should be able to start just after the ad"
    assert not any(c.start < b and c.end > a for c in candidates), "but none may overlap it"


def test_a_video_that_is_all_advertising_yields_no_clips_instead_of_ads():
    tr = make_transcript(EN_READ * 3)
    passages = commercial.detect(tr)
    avoid = [(p["start"], p["end"]) for p in passages]
    assert selector.select_clips(tr, num_clips=3, avoid=[(0, tr["duration"])]) == []
    assert selector.select_clips(tr, num_clips=3, clip_length=10, avoid=[(0, tr["duration"])]) == []
    assert avoid, "the read itself is detected"


def test_no_avoid_argument_behaves_exactly_as_before():
    tr = make_transcript(HOOK_MONEY * 4 + BORING * 4)
    assert selector.select_clips(tr, 2, 20) == selector.select_clips(tr, 2, 20, avoid=None) == selector.select_clips(tr, 2, 20, avoid=[])


# --------------------------------------------------------------------------- #
# Local LLM layer (fake Ollama: deterministic, no network)
# --------------------------------------------------------------------------- #
class _FakeOllama:
    """Stands in for requests: /api/tags lists a model, /api/chat answers with prepared JSON."""

    def __init__(self, answer):
        self.answer, self.prompts = answer, []

    def get(self, url, timeout=None):
        return _Resp({"models": [{"name": "tiny-model:1b", "size": 1}, {"name": "big-model:35b", "size": 99}]})

    def post(self, url, json=None, timeout=None):
        self.prompts.append(json)
        return _Resp({"message": {"content": self.answer if isinstance(self.answer, str) else self.answer(json)}})


class _Resp:
    def __init__(self, data):
        self._data = data

    def raise_for_status(self):
        pass

    def json(self):
        return self._data


def _use_fake_ollama(monkeypatch, answer):
    import requests

    fake = _FakeOllama(answer)
    monkeypatch.setattr(requests, "get", fake.get)
    monkeypatch.setattr(requests, "post", fake.post)
    monkeypatch.setenv("CLIPFORGE_SPONSOR_LLM", "auto")
    return fake


def _subtle_read():
    """A read the word cues cannot see: no sponsor word, no code, no link."""
    return [
        "That's what makes this next part fun.",
        "Meet Lumen, a tiny app that turns your notes into flashcards while you sleep.",
        "It quietly builds a study plan around the topics you keep forgetting.",
        "Honestly it changed how I prepare for exams.",
    ]


def test_the_word_cues_alone_miss_a_subtle_read_but_the_llm_layer_finds_it(monkeypatch):
    read = _subtle_read()
    tr = make_transcript(HOOK_MONEY + BORING * 2 + read + HOOK_MONEY)
    a, b = _span(tr, read)
    assert commercial.detect(tr, llm=False) == []
    units = selector._build_units(tr)
    first = next(i for i, u in enumerate(units) if u.text == read[0])
    last = next(i for i, u in enumerate(units) if u.text == read[-1])
    fake = _use_fake_ollama(monkeypatch, f'{{"segments":[{{"start":{first},"end":{last},"type":"sponsor"}}]}}')

    passages = commercial.detect(tr)
    assert len(passages) == 1 and passages[0]["kind"] == "sponsor" and "llm" in passages[0]["cues"]
    assert _covers(passages, a, b)
    assert fake.prompts[0]["model"] == "tiny-model:1b", "the smallest installed model is used by default"
    assert "[%d]" % first in fake.prompts[0]["messages"][1]["content"]


def test_llm_and_word_cue_passages_are_merged(monkeypatch):
    tr = make_transcript(EN_READ + HOOK_MONEY * 6 + _subtle_read())
    units = selector._build_units(tr)
    first = next(i for i, u in enumerate(units) if u.text == _subtle_read()[0])
    _use_fake_ollama(monkeypatch, f'{{"segments":[{{"start":{first},"end":{len(units)-1},"type":"self_promo"}}]}}')
    passages = commercial.detect(tr)
    assert len(passages) == 2 and passages[0]["kind"] == "sponsor" and passages[1]["kind"] == "promo"


@pytest.mark.parametrize("answer", ["not json at all", '{"segments":"nope"}', '{"segments":[{"start":"x","end":2}]}', "{}", ""])
def test_a_garbled_llm_answer_falls_back_to_the_word_cues(monkeypatch, answer):
    tr = make_transcript(HOOK_MONEY + EN_READ + HOOK_MONEY)
    _use_fake_ollama(monkeypatch, answer)
    assert commercial.detect(tr) == commercial.detect(tr, llm=False)


def test_llm_ids_are_clamped_and_reversed_ranges_fixed(monkeypatch):
    tr = make_transcript(HOOK_MONEY * 3)
    _use_fake_ollama(monkeypatch, '{"segments":[{"start":9999,"end":3,"type":"sponsor"}]}')
    passages = commercial.detect(tr)
    assert passages and passages[0]["end"] <= tr["duration"] + commercial.TAIL + 0.1


def test_an_unreachable_or_disabled_llm_changes_nothing(monkeypatch):
    import requests

    tr = make_transcript(HOOK_MONEY + EN_READ + HOOK_MONEY)

    def boom(*a, **k):
        raise ConnectionError("no ollama")

    monkeypatch.setattr(requests, "get", boom)
    monkeypatch.setenv("CLIPFORGE_SPONSOR_LLM", "auto")
    assert commercial.llm_model() is None
    assert commercial.detect(tr) == commercial.detect(tr, llm=False)
    monkeypatch.setenv("CLIPFORGE_SPONSOR_LLM", "off")
    assert commercial.llm_model() is None
    monkeypatch.setenv("CLIPFORGE_SPONSOR_LLM", "my-model:7b")
    assert commercial.llm_model() == "my-model:7b"


def test_a_failing_llm_request_never_breaks_detection(monkeypatch):
    import requests

    tr = make_transcript(HOOK_MONEY + EN_READ + HOOK_MONEY)
    fake = _use_fake_ollama(monkeypatch, "{}")

    def failing_post(*a, **k):
        raise TimeoutError("model too slow")

    monkeypatch.setattr(requests, "post", failing_post)
    assert commercial.detect(tr) == commercial.detect(tr, llm=False)


def test_long_transcripts_are_sent_in_overlapping_chunks(monkeypatch):
    tr = make_transcript((HOOK_MONEY + BORING) * 60)
    units = selector._build_units(tr)
    chunks = commercial._llm_chunks(units)
    assert len(chunks) > 1 and chunks[0][0] == 0 and chunks[-1][1] == len(units)
    for (a1, b1), (a2, b2) in zip(chunks, chunks[1:]):
        assert a2 < b1, "chunks overlap so a read cut by a boundary is seen whole"
        assert a2 > a1
