"""TikTok description + hashtags for a clip, made locally.

With Ollama running (any installed model, or ``CLIPFORGE_DESCRIBE_LLM``), a local
model writes a short hook-style caption from what is said in the clip. Without it
(or if the model answers badly) a built-in writer produces one from the same
facts: the streamer, the game / category, the platform and the clip's own words.
Either way the result is plain text ready to paste into TikTok.
"""

from __future__ import annotations

import json
import logging
import os
import random
import re
import unicodedata
from collections import Counter
from typing import List, Optional

logger = logging.getLogger(__name__)

_OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
_WORD_RE = re.compile(r"\w+", re.UNICODE)

# Words too common to make a useful hashtag (EN + FR, the app's main audiences).
_STOP = set(
    """
    that this with have what just like they them then there their your about would could
    really yeah okay going gonna want know think right because where when here were been
    dans pour avec mais tout tous fait faire cest c'est quoi comme alors donc trop bien
    vraiment ouais voila voilà juste encore quand elle elles nous vous ils sont était
    """.split()
)

_HOOKS = {
    "fr": [
        "{s} ne s'attendait pas à ça 😳",
        "Le chat est devenu complètement fou 😂",
        "Ce moment du live de {s} 💀",
        "Personne n'était prêt pour ça 😭",
        "{s} a vraiment fait ça en live 😱",
        "Attends la fin… 👀",
        "Le moment le plus fou du stream de {s} 🔥",
    ],
    "en": [
        "{s} was NOT ready for this 😳",
        "Chat went absolutely crazy 😂",
        "This moment from {s}'s stream 💀",
        "Nobody was ready for this 😭",
        "{s} really did this live 😱",
        "Wait for the end… 👀",
        "Craziest moment of {s}'s stream 🔥",
    ],
}


def _tag(text: str) -> str:
    """'League of Legends' -> 'leagueoflegends' (accents stripped, alnum only)."""
    norm = unicodedata.normalize("NFKD", text or "")
    norm = "".join(ch for ch in norm if not unicodedata.combining(ch))
    return re.sub(r"[^0-9a-zA-Z]", "", norm).lower()


def _keywords(text: str, n: int = 2) -> List[str]:
    words = [w.lower() for w in _WORD_RE.findall(text or "") if len(w) >= 5 and not w.isdigit()]
    counts = Counter(w for w in words if w not in _STOP)
    return [w for w, c in counts.most_common(n) if c >= 2]


def hashtags(streamer: str, platform: str, category: Optional[str], language: str, text: str) -> List[str]:
    lang = "fr" if language == "fr" else "en"
    tags = [_tag(streamer), _tag(category or ""), platform.lower()]
    tags += ["twitchfr", "streamerfr", "pourtoi", "fyp", "clip", "viral"] if lang == "fr" else ["streamer", "fyp", "clip", "viral", "foryou"]
    if platform.lower() == "kick":
        tags = [t for t in tags if t != "twitchfr"] + (["kickfr"] if lang == "fr" else [])
    tags += [_tag(k) for k in _keywords(text)]
    out: List[str] = []
    for t in tags:
        if t and len(t) >= 2 and t not in out:
            out.append(t)
    return ["#" + t for t in out[:10]]


def _fallback(streamer: str, platform: str, category: Optional[str], language: str, title: str, text: str, hype_reason: str) -> str:
    lang = "fr" if language == "fr" else "en"
    hooks = _HOOKS[lang]
    if "wild" in (hype_reason or ""):
        hook = hooks[1] if random.random() < 0.5 else hooks[6]
    else:
        hook = random.choice(hooks)
    hook = hook.format(s=streamer)
    quote = (title or "").strip()
    lines = [hook]
    if quote and len(quote.split()) >= 3:
        lines.append(f"« {quote} »" if lang == "fr" else f"\"{quote}\"")
    plat = "Kick" if platform.lower() == "kick" else "Twitch"
    credit = f"🎥 {streamer} en live sur {plat}" if lang == "fr" else f"🎥 {streamer} live on {plat}"
    if category:
        credit += f" · {category}"
    lines.append(credit)
    lines.append(" ".join(hashtags(streamer, platform, category, language, text)))
    return "\n".join(lines)


def _llm_model() -> Optional[str]:
    forced = os.environ.get("CLIPFORGE_DESCRIBE_LLM", "").strip()
    if forced:
        return forced
    import requests

    resp = requests.get(f"{_OLLAMA_URL}/api/tags", timeout=1.5)
    resp.raise_for_status()
    models = [m for m in resp.json().get("models", []) if "embed" not in m.get("name", "").lower()]
    # A small fast model is plenty for a caption; prefer the smallest installed.
    return min(models, key=lambda m: m.get("size", 0))["name"] if models else None


def _with_llm(streamer: str, platform: str, category: Optional[str], stream_title: Optional[str], language: str, text: str) -> Optional[str]:
    import requests

    model = _llm_model()
    if not model:
        return None
    lang_name = "French" if language == "fr" else "English" if language in (None, "", "en") else language
    prompt = (
        "You write TikTok captions for gaming/stream clip channels that get millions of views.\n"
        f"Streamer: {streamer} (on {platform}). Category: {category or 'unknown'}. Stream title: {stream_title or 'unknown'}.\n"
        f"What is said in the clip (auto transcript, may contain errors):\n\"\"\"{text[:1500]}\"\"\"\n\n"
        f"Write in {lang_name}. Return ONLY JSON: {{\"caption\": \"<one or two short punchy lines that make people watch "
        "to the end: curiosity, emotion, 1-2 emojis, no hashtags, do not invent facts not in the transcript>\", "
        "\"hashtags\": [\"<6 to 10 hashtags without #, mixing the streamer, the game, niche and broad viral tags>\"]}"
    )
    resp = requests.post(
        f"{_OLLAMA_URL}/api/generate",
        json={"model": model, "prompt": prompt, "stream": False, "format": "json", "keep_alive": "2m",
              "options": {"temperature": 0.8}},
        timeout=60,
    )
    resp.raise_for_status()
    data = json.loads(resp.json().get("response") or "{}")
    caption = str(data.get("caption") or "").strip()
    tags = [("#" + _tag(t)) for t in (data.get("hashtags") or []) if _tag(str(t))]
    if not caption or len(caption) > 300:
        return None
    base = hashtags(streamer, platform, category, language, text)
    merged: List[str] = []
    for t in base[:2] + tags + base[2:]:  # always credit the streamer + game first
        if t not in merged:
            merged.append(t)
    plat = "Kick" if platform.lower() == "kick" else "Twitch"
    credit = f"🎥 {streamer} en live sur {plat}" if language == "fr" else f"🎥 {streamer} live on {plat}"
    return f"{caption}\n{credit}\n{' '.join(merged[:10])}"


def describe_clip(
    *,
    streamer: str,
    platform: str,
    category: Optional[str],
    stream_title: Optional[str],
    language: Optional[str],
    title: str,
    text: str,
    reason: str = "",
) -> str:
    """Return a ready-to-paste TikTok description (caption, credit line, hashtags)."""
    lang = (language or "en").lower()
    try:
        out = _with_llm(streamer, platform, category, stream_title, lang, text)
        if out:
            return out
    except Exception as exc:  # noqa: BLE001 - no Ollama / bad answer: use the built-in writer
        logger.info("LLM description unavailable (%s); using the built-in one.", exc)
    return _fallback(streamer, platform, category, lang, title, text, reason)
