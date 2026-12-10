"""Clip selection — fully LOCAL.

This is NOT cloud "AI virality" detection. It is a transparent local heuristic:

1. The transcript is split into sentence-level *units* (from word timestamps when
   available, so a 25-second Whisper segment does not hide five sentences).
2. A sliding window starts at every plausible sentence start and ends at
   plausible sentence ends, giving thousands of candidate clips instead of one
   fixed tiling of the video.
3. Each candidate is scored 0-100 from explainable signals: opening hook, pace,
   dead air, topic focus, vocabulary richness, concrete details, a self-contained
   ending, length fit — minus filler words and intro / outro / sponsor chatter.
4. The final set is picked greedily with a diversity penalty (MMR) so the clips
   are non-overlapping *and* about different things.

An OPTIONAL, OFF-by-default scaffold can re-score the best candidates with a
*local* Ollama model. It still makes zero external API calls — Ollama runs on
localhost. Enable it by setting USE_OLLAMA=1.
"""

from __future__ import annotations

import logging
import math
import os
import re
import time
from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

# Length bounds (seconds). In adaptive mode a clip is at least MIN (scaled down
# for many-clip requests) and at most MAX; IDEAL is the fallback target.
MIN_CLIP_LEN = 30.0
MAX_CLIP_LEN = 90.0
IDEAL_CLIP_LEN = 40.0
# Live mode (a hype curve is given): target length, how much the curve weighs in
# the final score, and the smoothed level that counts as a peak worth a window.
LIVE_CLIP_LEN = 35.0
HYPE_WEIGHT = 0.6
HYPE_PEAK_MIN = 0.35

_SENT_END = (".", "!", "?", "।", "۔", "؟", "…", "。", "！", "？")
_CLOSERS = " \"'»”’)]}"

PAUSE_SPLIT = 0.8        # silence (s) that always ends a sentence unit
SOFT_PAUSE = 0.35        # silence that ends a unit once it is already long
SOFT_UNIT_LEN = 12.0
BOUNDARY_PAUSE = 0.5     # silence after a clip end that reads as a clean stop
MAX_ENDS_PER_START = 6   # candidate end points kept per start (best boundaries)
DIVERSITY_LAMBDA = 30.0  # score points removed per 1.0 of vocabulary similarity
MMR_POOL_MIN = 60

# Words that often mark hooks / strong or curiosity-driving statements.
# English + a few French / Spanish equivalents; extend freely.
STRONG_WORDS = {
    "how", "why", "what", "when", "who", "where", "best", "worst", "never",
    "always", "secret", "mistake", "biggest", "important", "actually", "truth",
    "realize", "realise", "amazing", "incredible", "stop", "avoid", "must",
    "everyone", "nobody", "money", "free", "new", "first", "tip", "tips",
    "pourquoi", "comment", "jamais", "secret", "erreur", "vérité", "gratuit",
    "por", "qué", "cómo", "nunca", "secreto", "error", "verdad",
}

# Openers that mean the window starts in the middle of a thought.
_CONTINUATIONS = {
    "and", "but", "so", "because", "which", "that", "then", "or", "also", "and",
    "et", "mais", "donc", "parce", "puis", "ou", "y", "pero", "porque", "entonces",
}

_FILLERS = {
    "um", "uh", "uhm", "umm", "er", "erm", "hmm", "like", "basically", "literally",
    "actually", "euh", "ben", "bah", "pues", "eh",
}
_FILLER_PHRASES = ("you know", "i mean", "sort of", "kind of")

# Chatter that makes a poor standalone clip.
_INTRO_PHRASES = (
    "welcome back", "hey guys", "hi guys", "hello everyone", "in this video",
    "today i'm going to", "today we're going to", "before we start", "bienvenue",
)
_OUTRO_PHRASES = (
    "subscribe", "like and", "hit the bell", "thanks for watching", "thank you for watching",
    "see you in the next", "link in the description", "in the description below",
    "sponsored by", "use code", "check out my", "follow me on", "abonne", "abonnez",
)

_WORD_RE = re.compile(r"\w+", re.UNICODE)
_DIGIT_RE = re.compile(r"\d")

_OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
_OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "").strip()


# --------------------------------------------------------------------------- #
# Data model
# --------------------------------------------------------------------------- #
@dataclass
class _Unit:
    """One sentence-level slice of the transcript."""

    start: float
    end: float
    text: str
    gap_after: float = 0.0
    blocked: bool = False   # inside a sponsored / promotional passage: never part of a clip

    def __post_init__(self) -> None:
        self.tokens: List[str] = _WORD_RE.findall(self.text.lower())

    @property
    def ends_sentence(self) -> bool:
        return self.text.rstrip(_CLOSERS).endswith(_SENT_END)


@dataclass
class _Candidate:
    start: float
    end: float
    text: str
    score: float
    reason: str
    vocab: frozenset


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #
def select_clips(
    transcript: dict,
    num_clips: int,
    clip_length: float | None = None,
    avoid: Sequence[Tuple[float, float]] | None = None,
    hype: Sequence[float] | None = None,
) -> List[dict]:
    """Return up to ``num_clips`` non-overlapping ``{start, end, title, score, reason}``.

    If ``clip_length`` is given (seconds), every clip is EXACTLY that long — the
    selector only chooses *where* to start (preferring starts whose cut lands on
    a sentence end). Otherwise the target length adapts to ``num_clips``: few
    clips -> longer windows, many clips -> shorter windows so they actually fit.

    ``avoid`` is a list of ``(start, end)`` seconds (e.g. sponsor reads, see
    ``app.commercial``): a clip never starts in, runs through, or ends in them, but it
    may start right after one or stop right before one.

    ``hype`` (live mode) is a per-second 0..1 excitement curve over the source (chat
    activity + loudness). With it, every candidate's score blends in how hyped its
    seconds were, and windows built around the curve's peaks are added too, so a
    moment chat exploded on is found even when nobody says a quotable sentence.
    """
    units = _build_units(transcript)
    if not units and not hype:
        return _fallback_even_split(transcript, num_clips, clip_length)
    blocked = _block_units(units, avoid or []) if units else 0

    duration = float(transcript.get("duration") or (units[-1].end if units else len(hype or [])))
    exact = float(clip_length) if clip_length and clip_length > 0 else None

    if exact is not None:
        target = exact
        candidates = _exact_candidates(units, exact, duration) if units else []
    else:
        target = (duration / num_clips) if (num_clips and duration) else IDEAL_CLIP_LEN
        target = max(10.0, min(MAX_CLIP_LEN, target * 0.85))
        if hype:  # live: short, punchy clips rather than a slice of the whole chunk
            target = min(target, LIVE_CLIP_LEN)
        candidates = _adaptive_candidates(units, target, duration) if units else []

    if hype:
        candidates += _hype_candidates(units, hype, target, duration, avoid or [])
        _blend_hype(candidates, hype)

    if not candidates:
        if blocked:
            return []  # everything usable is sponsored: an even split would just clip the ads
        return _fallback_even_split(transcript, num_clips, clip_length)

    if os.environ.get("USE_OLLAMA") == "1" and _ollama_available():
        try:
            _rescore_with_ollama(candidates, num_clips)
        except Exception as exc:  # noqa: BLE001 - always degrade to the heuristic
            logger.warning("Ollama scoring failed, using heuristic only: %s", exc)

    return _select(candidates, num_clips)


# --------------------------------------------------------------------------- #
# Units
# --------------------------------------------------------------------------- #
def _build_units(transcript: dict) -> List[_Unit]:
    words = transcript.get("words") or []
    units = _units_from_words(words) if words else []
    if not units:
        units = _units_from_segments(transcript.get("segments") or [])
    for a, b in zip(units, units[1:]):
        a.gap_after = max(0.0, b.start - a.end)
    return units


def _block_units(units: List[_Unit], avoid: Sequence[Tuple[float, float]]) -> int:
    """Flag every sentence that lies (mostly) inside an ``avoid`` range; returns how many."""
    count = 0
    for u in units:
        length = max(u.end - u.start, 0.01)
        for a, b in avoid:
            overlap = min(u.end, b) - max(u.start, a)
            if overlap >= 1.0 or overlap > 0.5 * length:
                u.blocked = True
                count += 1
                break
    return count


def _units_from_words(words: Sequence[dict]) -> List[_Unit]:
    units: List[_Unit] = []
    cur: List[dict] = []

    def flush() -> None:
        if cur:
            text = " ".join(w["word"] for w in cur).strip()
            if text:
                units.append(_Unit(float(cur[0]["start"]), float(cur[-1]["end"]), text))
            cur.clear()

    for k, w in enumerate(words):
        cur.append(w)
        token = str(w.get("word", "")).rstrip(_CLOSERS)
        nxt = words[k + 1] if k + 1 < len(words) else None
        gap = float(nxt["start"]) - float(w["end"]) if nxt else 0.0
        unit_len = float(w["end"]) - float(cur[0]["start"])
        if (
            nxt is None
            or token.endswith(_SENT_END)
            or gap >= PAUSE_SPLIT
            or (unit_len >= SOFT_UNIT_LEN and gap >= SOFT_PAUSE)
        ):
            flush()
    return units


def _units_from_segments(segments: Sequence[dict]) -> List[_Unit]:
    units = []
    for seg in segments:
        text = (seg.get("text") or "").strip()
        if text:
            units.append(_Unit(float(seg["start"]), float(seg["end"]), text))
    return units


# --------------------------------------------------------------------------- #
# Candidate generation
# --------------------------------------------------------------------------- #
def _is_start(units: List[_Unit], i: int) -> bool:
    return i == 0 or units[i - 1].ends_sentence or units[i - 1].gap_after >= SOFT_PAUSE


def _adaptive_candidates(units: List[_Unit], target: float, duration: float) -> List[_Candidate]:
    min_len = max(6.0, min(MIN_CLIP_LEN, target * 0.6))
    max_len = min(MAX_CLIP_LEN, max(target * 1.5, min_len + 6.0))
    out: List[_Candidate] = []

    for i in range(len(units)):
        if units[i].blocked or not _is_start(units, i):
            continue
        start = units[i].start
        ends: List[Tuple[float, int]] = []
        for j in range(i, len(units)):
            if units[j].blocked:
                break
            length = units[j].end - start
            if length > max_len:
                break
            if length < min_len or not (units[j].ends_sentence or units[j].gap_after >= BOUNDARY_PAUSE):
                continue
            # Prefer stops followed by a real pause, then ones near the target length.
            quality = min(units[j].gap_after, 1.5) - abs(length - target) / max(target, 1.0)
            ends.append((quality, j))
        ends.sort(reverse=True)
        for _, j in ends[:MAX_ENDS_PER_START]:
            out.append(_make_candidate(units, i, j, start, units[j].end, target, duration))
    return out


def _exact_candidates(units: List[_Unit], exact: float, duration: float) -> List[_Candidate]:
    out: List[_Candidate] = []
    total_end = units[-1].end
    for i in range(len(units)):
        if units[i].blocked or not _is_start(units, i):
            continue
        start = units[i].start
        end = min(start + exact, total_end)
        if end - start < max(6.0, exact * 0.5):
            continue  # short tail that cannot make a real clip
        j = i
        while j + 1 < len(units) and units[j + 1].start < end:
            j += 1
        if any(u.blocked for u in units[i : j + 1]):
            continue  # the fixed-length window would run into an ad
        out.append(_make_candidate(units, i, j, start, end, exact, duration))
    # A fixed length means fixed: keep end-of-video stubs only when the whole
    # video is shorter than the requested length.
    full = [c for c in out if c.end - c.start >= exact - 0.02]
    return full or out


def _make_candidate(
    units: List[_Unit], i: int, j: int, start: float, end: float, target: float, duration: float
) -> _Candidate:
    window = units[i : j + 1]
    text = " ".join(u.text for u in window)
    score, reason = _score_window(units, i, j, start, end, target, duration)
    vocab = frozenset(t for u in window for t in u.tokens if len(t) >= 4)
    return _Candidate(round(start, 2), round(end, 2), text, score, reason, vocab)


# --------------------------------------------------------------------------- #
# Live mode: hype curve (chat activity + loudness)
# --------------------------------------------------------------------------- #
def _smooth(values: Sequence[float], radius: int) -> List[float]:
    n = len(values)
    out = []
    for k in range(n):
        lo, hi = max(0, k - radius), min(n, k + radius + 1)
        out.append(sum(values[lo:hi]) / (hi - lo))
    return out


def _hype_candidates(
    units: List[_Unit],
    hype: Sequence[float],
    target: float,
    duration: float,
    avoid: Sequence[Tuple[float, float]],
) -> List[_Candidate]:
    """Windows built around the hype curve's peaks.

    The reaction (chat spamming, the streamer shouting) comes right after what
    caused it, so the peak sits at ~60-70% of the window: enough build-up for the
    clip to make sense, and the payoff before the cut. Edges snap to nearby
    sentence boundaries so a word is not cut in half.
    """
    curve = _smooth(hype, 2)
    n = len(curve)
    peaks = [
        k for k in range(n)
        if curve[k] >= HYPE_PEAK_MIN
        and curve[k] >= max(curve[max(0, k - 4): k + 5])
    ]
    peaks.sort(key=lambda k: -curve[k])
    kept: List[int] = []
    for k in peaks:
        if all(abs(k - q) >= target * 0.5 for q in kept):
            kept.append(k)
        if len(kept) >= 12:
            break

    out: List[_Candidate] = []
    for p in kept:
        for lead in (0.7, 0.55):
            start = max(0.0, p - lead * target)
            end = min(duration, start + target)
            start = max(0.0, end - target)
            # Snap to the closest sentence start/end within 3 s.
            near_s = [u.start for k, u in enumerate(units) if abs(u.start - start) <= 3.0 and _is_start(units, k)]
            if near_s:
                start = min(near_s, key=lambda s: abs(s - start))
            near_e = [u.end for u in units if abs(u.end - end) <= 3.0 and u.end > p]
            if near_e:
                end = min(near_e, key=lambda e: abs(e - end))
            if end - start < 8.0:
                continue
            if any(start < b and a < end for a, b in avoid):
                continue
            idx = [k for k, u in enumerate(units) if u.end > start and u.start < end]
            if idx and not any(units[k].blocked for k in idx):
                cand = _make_candidate(units, idx[0], idx[-1], start, end, target, duration)
                cand.start, cand.end = round(start, 2), round(end, 2)
            elif idx:
                continue
            else:
                cand = _Candidate(round(start, 2), round(end, 2), "", 30.0, "no speech", frozenset())
            out.append(cand)
    return out


def _blend_hype(candidates: List[_Candidate], hype: Sequence[float]) -> None:
    """Fold the hype over each window into its score (live mode)."""
    n = len(hype)
    for c in candidates:
        a, b = max(0, int(c.start)), min(n, int(math.ceil(c.end)))
        seg = hype[a:b]
        if not seg:
            continue
        peak = max(seg)
        mean = sum(seg) / len(seg)
        h = 0.65 * peak + 0.35 * mean
        where = (seg.index(peak)) / max(1, len(seg))
        if where > 0.92 or where < 0.08:  # cut right on the reaction, or no build-up
            h *= 0.8
        c.score = round(max(0.0, min(100.0, (1 - HYPE_WEIGHT) * c.score + HYPE_WEIGHT * 100.0 * h)), 1)
        if h >= 0.55:
            c.reason = "chat & stream went wild" + (", " + c.reason if c.reason not in ("average", "no speech") else "")
        elif h >= 0.35:
            c.reason = "chat reacting" + (", " + c.reason if c.reason not in ("average", "no speech") else "")


# --------------------------------------------------------------------------- #
# Scoring
# --------------------------------------------------------------------------- #
def _clamp01(x: float) -> float:
    return 0.0 if x < 0.0 else 1.0 if x > 1.0 else x


def _score_window(
    units: List[_Unit], i: int, j: int, start: float, end: float, target: float, duration: float
) -> Tuple[float, str]:
    """Score one window 0-100 and explain the strongest signals."""
    window = units[i : j + 1]
    tokens = [t for u in window for t in u.tokens]
    n = len(tokens)
    length = max(end - start, 1.0)
    if n == 0:
        return 0.0, "no speech"
    text = " ".join(u.text for u in window)
    lowered = text.lower()

    # -- pace: spoken words per second; ~2-3.6 is a natural, engaging delivery.
    wps = n / length
    if wps < 2.0:
        pace = _clamp01((wps - 0.7) / 1.3)
    elif wps <= 3.6:
        pace = 1.0
    else:
        pace = _clamp01(1.0 - (wps - 3.6) / 3.5 * 0.4)

    # -- dead air: long silences inside the window.
    silence = sum(min(u.gap_after, 5.0) for u in window[:-1])
    dead_air = 1.0 - _clamp01((silence / length) / 0.30)

    # -- hook: what the first ~8 seconds promise.
    opening, opening_len = [], 0.0
    for u in window:
        opening.append(u)
        opening_len = u.end - start
        if opening_len >= 8.0:
            break
    open_text = " ".join(u.text for u in opening)
    open_tokens = [t for u in opening for t in u.tokens]
    hook = 0.0
    if "?" in open_text or "؟" in open_text:
        hook += 0.4
    if _DIGIT_RE.search(open_text):
        hook += 0.2
    hook += min(0.4, 0.2 * sum(1 for t in open_tokens if t in STRONG_WORDS))
    hook = _clamp01(hook)
    starts_mid_thought = bool(open_tokens) and open_tokens[0] in _CONTINUATIONS
    if starts_mid_thought:
        hook *= 0.3

    # -- engagement: questions / exclamations; concrete: numbers & figures.
    per100 = 100.0 / n
    engagement = _clamp01(((text.count("?") + text.count("!") + text.count("؟")) * per100) / 3.0)
    concrete = _clamp01((sum(1 for t in tokens if _DIGIT_RE.search(t)) * per100) / 2.0)

    # -- richness & focus, on content-length words only.
    content = [t for t in tokens if len(t) >= 4]
    richness = _clamp01((len(set(content)) / max(1, len(content)) - 0.35) / 0.35) if content else 0.0
    long_words = [t for t in content if len(t) >= 5]
    if long_words:
        top3 = sum(c for _, c in Counter(long_words).most_common(3))
        focus = _clamp01((top3 / len(long_words) - 0.05) / 0.20)
    else:
        focus = 0.0

    # -- closure: does the cut land on a finished thought?
    last = window[-1]
    if end >= last.end - 0.05:
        closure = 1.0 if last.ends_sentence else 0.35
        if last.gap_after >= BOUNDARY_PAUSE:
            closure = 1.0
    else:  # fixed-length cut: reward starts whose cut falls near a sentence end
        near = min(
            (abs(u.end - end) for u in window if u.ends_sentence),
            default=99.0,
        )
        closure = 1.0 if near <= 0.8 else 0.6 if near <= 2.0 else 0.35

    sigma = 0.35 * max(target, 1.0)
    length_fit = math.exp(-(((length - target) / sigma) ** 2))

    score = 100.0 * (
        0.22 * hook
        + 0.10 * engagement
        + 0.06 * concrete
        + 0.08 * richness
        + 0.10 * focus
        + 0.12 * pace
        + 0.08 * dead_air
        + 0.12 * closure
        + 0.12 * length_fit
    )

    # -- penalties
    filler_hits = sum(1 for t in tokens if t in _FILLERS) + sum(lowered.count(p) for p in _FILLER_PHRASES)
    score -= 10.0 * _clamp01((filler_hits / n) / 0.08)
    if any(p in lowered for p in _OUTRO_PHRASES):
        score -= 15.0
    if (start < 20.0 or start < 0.02 * duration) and any(p in lowered for p in _INTRO_PHRASES):
        score -= 12.0

    strengths = [
        (hook, "strong opening hook"),
        (closure, "ends on a finished thought"),
        (focus, "stays on one topic"),
        (pace, "good pacing"),
        (engagement, "questions / emphasis"),
        (concrete, "concrete numbers"),
    ]
    good = [label for value, label in sorted(strengths, key=lambda s: -s[0]) if value >= 0.6][:3]
    if starts_mid_thought:
        good.append("(starts mid-thought)")
    return round(max(0.0, min(100.0, score)), 1), ", ".join(good) or "average"


# --------------------------------------------------------------------------- #
# Selection
# --------------------------------------------------------------------------- #
def _overlaps(a: _Candidate, b: _Candidate) -> bool:
    return a.start < b.end and b.start < a.end


def _jaccard(a: frozenset, b: frozenset) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _select(candidates: List[_Candidate], num_clips: int) -> List[dict]:
    """Best non-overlapping, mutually diverse windows; then fill up to ``num_clips``."""
    ranked = sorted(candidates, key=lambda c: (-c.score, c.start))
    pool = ranked[: max(MMR_POOL_MIN, num_clips * 12)]
    chosen: List[_Candidate] = []

    while len(chosen) < num_clips:
        best: Optional[_Candidate] = None
        best_value = -1e9
        for cand in pool:
            if any(_overlaps(cand, c) for c in chosen):
                continue
            similarity = max((_jaccard(cand.vocab, c.vocab) for c in chosen), default=0.0)
            value = cand.score - DIVERSITY_LAMBDA * similarity
            if value > best_value:
                best, best_value = cand, value
        if best is None:
            break
        chosen.append(best)

    if len(chosen) < num_clips:  # fill pass: any remaining gap, in time order
        for cand in sorted(candidates, key=lambda c: c.start):
            if len(chosen) >= num_clips:
                break
            if not any(_overlaps(cand, c) for c in chosen):
                chosen.append(cand)

    chosen.sort(key=lambda c: c.start)
    return [
        {
            "start": c.start,
            "end": c.end,
            "title": _derive_title(c.text),
            "score": c.score,
            "reason": c.reason,
        }
        for c in chosen
    ]


# --------------------------------------------------------------------------- #
# Titles
# --------------------------------------------------------------------------- #
_LEADING_FILLER = re.compile(
    r"^(?:(?:so|and|but|um+|uh+|well|okay|ok|like|yeah|right|now|then)\b[\s,.-]*)+", re.IGNORECASE
)
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?…।۔؟])\s+")
_TRAILING_JUNK = re.compile(r"[\s,;:.\-–—]+$|\b(?:and|or|but|the|a|an|to|of|so|that)$", re.IGNORECASE)


def _derive_title(text: str, max_words: int = 8) -> str:
    """Short hook title: the most hook-like early sentence, trimmed to ``max_words``."""
    cleaned = re.sub(r"\s+", " ", text or "").strip()
    if not cleaned:
        return "Clip"

    sentences = [s for s in _SENTENCE_SPLIT.split(cleaned) if s.strip()][:3] or [cleaned]

    def hookiness(sentence: str) -> int:
        tokens = _WORD_RE.findall(sentence.lower())
        return (
            2 * (("?" in sentence) or ("؟" in sentence))
            + int(bool(_DIGIT_RE.search(sentence)))
            + min(2, sum(1 for t in tokens if t in STRONG_WORDS))
        )

    best = max(sentences, key=lambda s: (hookiness(s), -sentences.index(s)))
    best = _LEADING_FILLER.sub("", best).strip() or sentences[0]
    words = best.split(" ")
    title = " ".join(words[:max_words])
    for _ in range(3):
        trimmed = _TRAILING_JUNK.sub("", title).strip()
        if trimmed == title:
            break
        title = trimmed
    if not title:
        return "Clip"
    if title.islower() or title.isupper():
        title = title[0].upper() + title[1:].lower() if title.isupper() else title[0].upper() + title[1:]
    return title


# --------------------------------------------------------------------------- #
# Fallback
# --------------------------------------------------------------------------- #
def _fallback_even_split(
    transcript: dict, num_clips: int, clip_length: float | None = None
) -> List[dict]:
    """Last resort: split the duration into even windows (no usable transcript)."""
    duration = float(transcript.get("duration") or 0.0)
    if duration <= 0:
        return []

    if clip_length and clip_length > 0:
        clip_len = float(clip_length)
        n = max(1, min(num_clips, int(duration // clip_len) or 1))
    else:
        n = max(1, min(num_clips, 10))
        clip_len = min(MAX_CLIP_LEN, max(MIN_CLIP_LEN, duration / n))
    clips: List[dict] = []
    cursor = 0.0
    idx = 1
    while cursor < duration and len(clips) < n:
        end = min(cursor + clip_len, duration)
        if end - cursor < 3.0:
            break
        clips.append(
            {"start": round(cursor, 2), "end": round(end, 2), "title": f"Clip {idx}",
             "score": 0.0, "reason": "even split (no transcript)"}
        )
        cursor = end
        idx += 1
    return clips


# --------------------------------------------------------------------------- #
# Optional LOCAL Ollama re-scoring (OFF by default; localhost only)
# --------------------------------------------------------------------------- #
_OLLAMA_BUDGET_S = 120.0   # total wall-clock we allow the local model per job
_OLLAMA_CALL_TIMEOUT_S = 30.0


def _ollama_model() -> Optional[str]:
    """The configured model, else the first one installed on the local server."""
    if _OLLAMA_MODEL:
        return _OLLAMA_MODEL
    import requests

    resp = requests.get(f"{_OLLAMA_URL}/api/tags", timeout=2.0)
    resp.raise_for_status()
    models = resp.json().get("models") or []
    return models[0]["name"] if models else None


def _ollama_available() -> bool:
    try:
        import requests

        return requests.get(f"{_OLLAMA_URL}/api/tags", timeout=1.5).status_code == 200
    except Exception:  # noqa: BLE001
        return False


def _rescore_with_ollama(candidates: List[_Candidate], num_clips: int) -> None:
    """Blend a local model's 0-100 interest score into the top candidates, in place.

    Only the heuristic's best few are sent, within a fixed time budget; the final
    score is the mean of heuristic and model. Any failure raises so the caller can
    fall back to the pure heuristic.
    """
    import json

    import requests

    model = _ollama_model()
    if not model:
        raise RuntimeError("No local Ollama model is installed")

    pool = sorted(candidates, key=lambda c: -c.score)[: max(6, num_clips * 3)]
    deadline = time.monotonic() + _OLLAMA_BUDGET_S
    rescored = 0
    for cand in pool:
        if time.monotonic() >= deadline:
            break
        prompt = (
            "You rate short-video clip candidates. Given the transcript snippet, reply "
            'with ONLY JSON: {"score": <0-100 integer, how gripping and self-contained '
            'it is>, "title": "<hook title, max 8 words, same language as the text>"}.\n\n'
            f"Transcript:\n{cand.text[:1200]}"
        )
        resp = requests.post(
            f"{_OLLAMA_URL}/api/generate",
            json={
                "model": model, "prompt": prompt, "stream": False, "format": "json",
                "options": {"temperature": 0.2, "num_predict": 80},
            },
            timeout=_OLLAMA_CALL_TIMEOUT_S,
        )
        resp.raise_for_status()
        try:
            data = json.loads(resp.json().get("response", "{}"))
            llm_score = max(0.0, min(100.0, float(data["score"])))
        except (ValueError, KeyError, TypeError):
            continue
        cand.score = round((cand.score + llm_score) / 2.0, 1)
        cand.reason = (cand.reason + ", " if cand.reason != "average" else "") + "local-LLM approved"
        rescored += 1
    if not rescored:
        raise RuntimeError("Ollama returned no usable scores")
