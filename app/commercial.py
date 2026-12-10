"""Find sponsored / promotional passages in a transcript, so clips can avoid them.

A sponsor read has a recognisable shape in the words alone: a disclosure ("this video
is sponsored by ..."), some product talk, then a call to action ("use code X", "link
in the description", "30% off", "free trial"), often closed by a hand-back ("anyway,
back to the video"). This module scores each sentence for three families of cues -

* **disclosure** - sponsorship / paid partnership / brought-to-you-by wording,
* **call to action** - promo codes, links, trials, discounts, sign-ups, URLs,
* **self-promotion** - subscribe, merch, course, newsletter, Patreon, "follow me on"

in English, French, Spanish, German, Portuguese and Italian (the phrases rarely
collide across languages, so no language detection is needed), groups nearby cues
into one passage, and stretches it to the real start and end of the read.

It is deliberately *evidence-based*: a single "use code" in a programming video does
not make a sponsor read; a passage needs a disclosure, or several independent cues.
Everything runs locally on the transcript - no model, no network.
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
import unicodedata
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from . import selector

logger = logging.getLogger(__name__)

# -- cue weights ------------------------------------------------------------
W_DISCLOSURE = 4.0
W_CTA = 2.0
W_PROMO = 1.5
W_WEAK = 0.7

# -- grouping ---------------------------------------------------------------
KEEP_SCORE = 3.5            # passage score needed when there is no explicit disclosure
CLUSTER_GAP = 30.0          # seconds between cue sentences that still belong to one read
DISCLOSURE_REACH = 100.0    # after a disclosure, look this far ahead for the closing call to action
DISCLOSURE_DEFAULT = 25.0   # a lone disclosure with no call to action after it: assume this much read
TAIL = 2.0                  # seconds kept after the last cue sentence
MAX_PASSAGE = 240.0         # a read longer than this is not believable: cut it
MIN_PASSAGE = 4.0


def _norm(text: str) -> str:
    """Lower-case, strip accents, keep letters/digits/%/$/. , turn the rest into single spaces."""
    text = unicodedata.normalize("NFKD", text.lower())
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = re.sub(r"[’'`´]", " ", text)
    text = re.sub(r"[^\w%$€£.]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _rx(patterns: Sequence[str]) -> re.Pattern:
    return re.compile("|".join(f"(?:{p})" for p in patterns))


# Every entry: (label, weight, regex). Regexes run on _norm() text (accents removed).
_URL_TLD = r"(?:com|fr|io|co|app|tv|net|org|ai|dev|gg|shop|store|be|ca|de|es|it|uk)"
# words that follow "use code" in ordinary speech (programming, prose) rather than a promo code
_NOT_A_CODE = (r"(?:review|reviews|base|bases|editor|editors|block|blocks|snippet|snippets|example|examples|here|below|above|"
               r"that|this|these|those|in|to|from|or|and|the|a|an|for|as|is|are|of|with|when|if|then|like|which|where|inside|"
               r"generation|generator|completion|assistant|quality|style|formatting)\b")
CUES: List[Tuple[str, float, re.Pattern]] = [
    # ---- disclosure ------------------------------------------------------
    ("disclosure", W_DISCLOSURE, _rx([
        r"\bsponsored by\b", r"\bsponsorise(?:e|s)? par\b", r"\bpatrocinad[oa]s? (?:por|pel[oa]s?)\b", r"\bgesponsert von\b",
        r"\bsponsorizzat[oa] da\b",
        r"\b(?:this|today s|the) (?:video|episode|segment|show|ad) (?:is|was|has been) (?:sponsored|brought to you|made possible)\b",
        r"\bbrought to you by\b", r"\bmade possible by\b", r"\bpaid (?:promotion|partnership|sponsorship|advertisement|ad)\b",
        r"\b(?:cette|la) video (?:est|a ete) (?:sponsorisee|realisee en partenariat|realisee en collaboration|financee|offerte)\b",
        r"\bcette video (?:vous )?est presentee par\b", r"\bpartenariat remunere\b", r"\bcontenu sponsorise\b",
        r"\beste video (?:esta|fue) patrocinad[oa]\b", r"\bdieses video (?:wird|ist) (?:gesponsert|unterstutzt)\b",
        r"\b(?:thanks?|thank you|merci|gracias|danke|obrigado) (?:so much |a |beaucoup a )?.{0,45}"
        r"(?:for sponsoring|pour (?:son|leur|le) (?:sponsor|soutien|partenariat)|d avoir sponsorise|por patrocinar|fur die unterstutzung)\b",
        r"\bfor sponsoring (?:this|today s|the|my)\b", r"\bpartenaire de (?:cette|la) video\b",
        r"\b(?:our|my|today s|this video s|this episode s) sponsor\b", r"\b(?:notre|mon) sponsor\b", r"\bnuestro patrocinador\b", r"\bunser sponsor\b",
        r"\bsponsor (?:of|de|do|di) (?:this|today s|the|cette|cet|la|ma|mon|esta|este|dieses) (?:video|episode|show|emission|podcast)\b",
        r"اسپانسر|प्रायोजित|स्पॉन्सर|راعي",
    ])),
    ("ad-word", W_WEAK, _rx([r"\bwerbung\b", r"\bpublicidad\b", r"\bpubblicita\b", r"\bpublicite\b", r"\bpublipost\b", r"\bpub\b"])),
    ("partnership", 3.0, _rx([
        r"\bin (?:partnership|collaboration) with\b", r"\ben partenariat avec\b", r"\ben collaboration (?:commerciale )?avec\b",
        r"\bin zusammenarbeit mit\b", r"\bin collaborazione con\b", r"\bem parceria com\b", r"\ben colaboracion con\b",
        r"\baffiliate link\b", r"\blien affilie\b",
    ])),
    ("brand-intro", 2.5, _rx([
        r"\b(?:our|my) (?:good |great |old )?friends (?:at|from|over at|of)\b", r"\bfriends (?:at|from|over at) [a-z]",
        r"\b(?:we|i|they) (?:have )?(?:partnered|teamed up|are partnering|are teaming up) with\b", r"\bpartnered with\b",
        r"\b(?:a |one )?(?:big|huge|special|massive|quick|great) (?:thanks?|thank you|shout ?out) to\b", r"\bshout ?out to\b",
        r"\bthanks? to [a-z][a-z0-9 ]{1,30} for (?:supporting|making|helping|sponsoring|partnering)\b",
        r"\b(?:supported|powered|presented) by\b", r"\bwho (?:make|made|makes|support|supports) (?:this|today s|the) (?:video|episode)(?: possible)?\b",
        r"\benter our (?:friends|sponsor|partner)\b", r"\bnos amis (?:de|chez)\b", r"\bnotre partenaire\b", r"\bnotre ami\w* (?:de|chez)\b",
        r"\bnuestros amigos de\b", r"\bunsere freunde (?:von|bei)\b", r"\bun (?:grand|enorme) merci a [a-z]",
    ])),
    ("sponsor-word", 1.2, _rx([r"\bsponsor(?:s|ing|ed|ship|ise|isee|ises)?\b", r"\bpatrocin\w+\b", r"\bsponsoriz\w+\b"])),
    # ---- call to action --------------------------------------------------
    ("promo-code", 2.5, _rx([
        r"\b(?:promo|promotional|discount|coupon|voucher|referral|partner) code\b", r"\bcode (?:promo|de reduction|de parrainage|partenaire)\b",
        r"\b(?:use|enter|using|with|utilise\w*|utilisez|tape\w*|avec|usa|usar|use o|nutze|mit dem|usa il) (?:my |the |our |le |mon |el |o |il |dem )?"
        r"(?:promo |discount |coupon |referral |partner )?(?:code|codigo|codice)\s+(?!" + _NOT_A_CODE + r")[a-z0-9]{2,}\b",
        r"\bcodigo (?:promocional|de descuento|de desconto)\b", r"\b(?:rabatt|gutschein)code\b", r"\bcodice sconto\b",
        r"\bcode [a-z0-9]{2,} (?:for|to get|at checkout|and (?:you )?(?:get|save)|pour|para|fur|per)\b",
    ])),
    ("link-in-description", W_CTA, _rx([
        r"\b(?:link|links|lien|liens|enlace|enlaces|link) (?:is |are |est |sont )?(?:in|down in|below in|en|dans|na|in der|in) (?:the |la |le |a |der )?"
        r"(?:description|descriptif|descripcion|descricao|beschreibung|descrizione|comments?|commentaires?|bio|pinned comment|commentaire epingle)\b",
        r"\b(?:link|links|lien|liens) (?:down )?below\b", r"\blien ci dessous\b", r"\bcliqu\w+ sur (?:le|mon|ce) lien\b",
        r"\bclick (?:the|on the|on my|this|that) link\b", r"\b(?:use|utilise\w*) (?:my|the|mon|le) link\b",
    ])),
    ("offer", 2.5, _rx([
        r"\b\d{1,3}\s?(?:%|percent|pour ?cent|por ciento|prozent) (?:off|de (?:reduction|remise|descuento|desconto)|rabatt|di sconto)\b",
        r"\b(?:free|gratuit|gratis|kostenlos|gratuito) (?:trial|for \d+ days|essai|prueba|test)\b", r"\b(?:essai|prueba|teste|test) (?:gratuit|gratis|gratuito|kostenlos)\b",
        r"\bfree (?:for )?(?:the )?first (?:month|year|\d+ days)\b", r"\b(?:premier|1er) mois (?:offert|gratuit)\b",
        r"\b(?:limited time|exclusive|special|limited) (?:offer|deal|discount)\b", r"\boffre (?:exclusive|speciale|limitee|reservee)\b",
        r"\b(?:money back|satisfait ou rembourse|reembolso|geld zuruck) ?(?:guarantee|garantie)?\b", r"\bmoney back guarantee\b",
        r"\b(?:remise|reduction|discount|descuento|rabatt|sconto) (?:de |of |of up to |jusqu a )?\d+\b", r"\bjusqu a \d+ ?%",
        r"\bfree shipping\b|\blivraison (?:offerte|gratuite)\b",
    ])),
    ("go-to", 2.0, _rx([
        r"\b(?:go to|head (?:over )?to|visit|click|check out|try|get) [a-z0-9\-]{2,30}\s?(?:\.|dot |point )\s?(?:com|fr|io|co|app|tv|net|org|ai)\b",
        r"\b(?:go to|head (?:over )?to|visit) [a-z0-9\-]{2,30} (?:slash|/) [a-z0-9\-_]+\b",
        r"\b(?:the )?first (?:\d{2,6}|thousand|hundred) (?:people|of you|users|customers|listeners|viewers)\b",
    ])),
    ("signup", 1.5, _rx([
        r"\b(?:sign up|signup|create an account)\b(?: (?:for|to|at|today|now|using|through|with))?",
        r"\b(?:inscri\w+|creez un compte|crea tu cuenta|registrate|anmelden) (?:vous |toi |gratuitement )?(?:sur|via|avec|gratuitement|en|bei)\b",
        r"\bdownload (?:the|their|our|my) (?:app|application)\b", r"\btelecharg\w+ (?:l |la |leur )?(?:app|application)\b",
        r"\bget started (?:for free|today|now)\b", r"\bcheck out (?:their|the|this) (?:website|app|product|link|site)\b",
        r"\b(?:visit|go to|head (?:over )?to|rendez vous sur|va sur|allez sur|visita|besuche)\b [a-z0-9.\- ]{0,40}\b(?:dot|point|punto) ?(?:com|fr|io|co)\b",
    ])),
    ("url", 1.5, _rx([
        rf"\b[a-z0-9][a-z0-9\-]{{1,30}}\s?(?:dot|point|punto) ?{_URL_TLD}\b",
        rf"\b[a-z0-9][a-z0-9\-]{{1,30}}\s?\.\s?{_URL_TLD}\b(?:\s?(?:slash|/)\s?[a-z0-9\-_]+)?",
        r"\bslash [a-z0-9\-_]{3,}\b",
    ])),
    # ---- self promotion --------------------------------------------------
    ("self-promo", W_PROMO, _rx([
        r"\bsubscribe\b", r"\b(?:smash|hit|press) (?:the )?(?:like|bell)\b", r"\bnotification bell\b", r"\blike and subscribe\b",
        r"\b(?:abonn\w+|abonne|abonnez) (?:toi|vous)\b", r"\bpense a t abonner\b", r"\bactive\w* la cloche\b", r"\bcloche de notification\b",
        r"\bsuscribete\b|\bactiva la campana\b|\bdale (?:like|me gusta)\b", r"\babonniert|\babonnieren\b|\biscriviti\b|\binscreva se\b",
        r"\b(?:patreon|tipeee|utip|onlyfans|ko fi)\b", r"\b(?:my|our|mon|ma|mes|mi|mein|meine) (?:new |nouvelle |nouveau |other |autre |second |deuxieme )?"
        r"(?:merch|merchandise|newsletter|course|formation|boutique|shop|store|podcast|book|livre|livro|libro|buch|second channel|other channel|autre chaine|deuxieme chaine|discord|community|communaute)\b",
        r"\b(?:check out|watch|see) (?:my|our) (?:full |other |latest |new |last |previous |whole |complete )?(?:video|videos|channel|playlist|series)\b",
        r"\b(?:in|at|on) (?:my|our) (?:shop|store|merch (?:store|shop)|website)\b", r"\b(?:our|my) (?:shop|store)\b", r"\brewards? program\b",
        r"\b(?:regarde|regardez|va voir|allez voir) (?:ma|mon|mes|la|notre) (?:derniere |autre |nouvelle |precedente )?(?:video|videos|chaine)\b",
        r"\b[a-z0-9\-]*(?:store|shop|merch)[a-z0-9\-]*\s?(?:\.|dot |point )\s?(?:com|fr|io|co)\b",
        r"\bfollow me on\b|\bsuis moi sur\b|\bsuivez moi sur\b|\bsiguenos en\b|\bfolge mir auf\b",
        r"\bjoin (?:the|our|my) (?:discord|community|membership|patreon|newsletter)\b|\brejoins?\w* (?:le|mon|notre) discord\b",
        r"\b(?:become|devenez|deviens) (?:a |un )?(?:member|membre|patron)\b",
    ])),
    # ---- weak marketing language ------------------------------------------
    ("pitch", 1.0, _rx([
        r"\b(?:their|the|this|our) (?:app|platform|service|product|website|program|tool|software|course|camp|subscription) (?:is|lets|allows|helps|makes|gives|has|offers|comes)\b",
        r"\b(?:it s|it is) (?:a|an) (?:app|platform|service|tool|program|subscription)\b", r"\bfor free\b", r"\bgratuitement\b",
        r"\b(?:you can|you ll|you will|vous pouvez|tu peux|puedes) (?:try|get|use|download|start|test|essayer|telecharger|tester|probar)\b",
        r"\b(?:if you|si tu|si vous|si usted) (?:like|want|are|need|enjoy|aimes|veux|voulez|quieres)\b .{0,60}\b(?:check|try|go|essaie|regarde|va)\b",
        r"\bhurry\b|\bdepechez\b|\bdon t miss\b|\bne ratez pas\b",
    ])),
    ("marketing", W_WEAK, _rx([
        r"\b(?:plans?|prices?|pricing|abonnements?|tarifs?) (?:start|starts|commence\w*|a partir)\b", r"\bper (?:month|year)\b|\bpar (?:mois|an)\b|\bau mois\b",
        r"\bfor just \$?\d+|\bpour (?:seulement|juste) \d+\b", r"\bat checkout\b|\bau moment (?:du|de) (?:payer|paiement)\b",
        r"\bpremium\b|\bpro plan\b|\bguarantee\b|\bgarantie\b|\bcheckout\b|\bcheck ?out (?:page)?\b",
        r"\b(?:best|meilleur\w*) (?:deal|offre|price|prix)\b", r"\bon sale\b|\ben promo(?:tion)?\b|\bsoldes?\b",
    ])),
]

_CTA_LABELS = {"promo-code", "link-in-description", "offer", "signup", "url", "self-promo"}

# Sentences that open a read ("but first...") or hand back to the video ("anyway...").
_LEAD_IN = _rx([r"\bbut first\b", r"\bbefore we (?:continue|start|get into|dive|go on)\b", r"\breal quick\b", r"\bquick (?:break|word|message)\b",
                r"\ba word from\b", r"\bmais d abord\b", r"\bavant de (?:commencer|continuer|poursuivre|reprendre)\b", r"\bun petit mot\b",
                r"\bpetite pause\b", r"\bpero primero\b", r"\baber zuerst\b"])
_HAND_BACK = _rx([r"\bback to (?:the|our|today s) (?:video|show|episode|topic|story|main)\b", r"\blet s get back\b", r"\banyway(?:s)?\b",
                  r"\bon (?:reprend|revient|repart)\b", r"\brevenons\b", r"\bretour a\b", r"\bbref\b", r"\breprenons\b", r"\bvolvamos\b", r"\bzuruck zu\b"])


@dataclass
class Passage:
    start: float
    end: float
    kind: str                      # "sponsor" (paid / partner read) or "promo" (self-promotion)
    score: float
    cues: List[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {"start": round(self.start, 2), "end": round(self.end, 2), "kind": self.kind,
                "score": round(self.score, 1), "cues": self.cues}


def score_text(text: str) -> Tuple[float, List[str]]:
    """Total cue weight of one sentence and the labels that fired (each label counts once)."""
    norm = _norm(text)
    total, labels = 0.0, []
    for label, weight, rx in CUES:
        if rx.search(norm) or (label == "disclosure" and rx.search(text.lower())):
            total += weight
            labels.append(label)
    return min(total, 9.0), labels


def detect(transcript: dict, llm: Optional[bool] = None) -> List[dict]:
    """Commercial passages of a transcript as ``[{start, end, kind, score, cues}]``.

    The word-cue analysis (``detect_lexicon``) always runs. When a local LLM is available
    (Ollama on localhost, see ``llm_model``) it also reads the transcript and its passages
    are merged in: it understands pitches the cue lists cannot ("that's why we love our
    friends at ..."). ``llm=False`` forces the cue analysis only; ``llm=None`` uses the
    LLM when one is installed. Any LLM failure silently falls back to the cue analysis.
    """
    found = detect_lexicon(transcript)
    if llm is False:
        return found
    try:
        extra = detect_llm(transcript)
    except Exception:  # noqa: BLE001 - optional layer, never fail the job over it
        logger.warning("Local LLM sponsor check failed; using word cues only.", exc_info=True)
        extra = None
    return _merge(found + extra) if extra else found


def detect_lexicon(transcript: dict) -> List[dict]:
    """Word-cue detection only (no model, no network)."""
    units = selector._build_units(transcript)
    if not units:
        return []
    scored = [score_text(u.text) for u in units]
    cue_idx = [i for i, (s, _) in enumerate(scored) if s >= W_PROMO]     # sentences that are cues on their own
    if not cue_idx:
        return []

    # 1) group cue sentences that are close together
    clusters: List[List[int]] = [[cue_idx[0]]]
    for i in cue_idx[1:]:
        prev = clusters[-1][-1]
        if units[i].start - units[prev].end <= CLUSTER_GAP:
            clusters[-1].append(i)
        else:
            clusters.append([i])

    passages: List[Passage] = []
    for group in clusters:
        labels = sorted({l for i in group for l in scored[i][1]})
        strong = any(l in ("disclosure", "partnership") for l in labels)
        first, last = group[0], group[-1]
        # marketing / weak sentences inside the span add weight too
        span = range(first, last + 1)
        score = sum(scored[i][0] for i in span)
        promo_only = set(labels) <= {"self-promo", "marketing"}
        if not strong and score < KEEP_SCORE and not (promo_only and score >= W_PROMO):
            continue
        passages.append(Passage(units[first].start, units[last].end, "promo" if promo_only else "sponsor", score, labels))

    # 2) a disclosure starts a read that usually runs to a call to action further on: reach for it
    for p in passages:
        if p.kind != "sponsor" or not ({"disclosure", "partnership"} & set(p.cues)):
            continue
        has_cta = bool(set(p.cues) & _CTA_LABELS)
        later = [i for i in cue_idx if units[i].start > p.end and units[i].start - p.end <= DISCLOSURE_REACH
                 and set(scored[i][1]) & _CTA_LABELS]
        if later:
            end_i = later[-1]
            # follow the call to action through its own neighbouring cue sentences
            while end_i + 1 < len(units) and end_i + 1 in cue_idx and units[end_i + 1].start - units[end_i].end <= CLUSTER_GAP:
                end_i += 1
            p.end = max(p.end, units[end_i].end)
        elif not has_cta:
            p.end = max(p.end, p.start + DISCLOSURE_DEFAULT)

    # 3) stretch to the real edges: the lead-in sentence before, the hand-back sentence after
    starts = [u.start for u in units]
    for p in passages:
        k = max(i for i, s in enumerate(starts) if s <= p.start + 1e-6)
        if k > 0 and _LEAD_IN.search(_norm(units[k - 1].text)) and p.start - units[k - 1].start <= 12:
            p.start = units[k - 1].start
        ends = [i for i, u in enumerate(units) if u.end >= p.end - 1e-6]
        if ends:
            e = ends[0]
            if e + 1 < len(units) and units[e + 1].start - units[e].end <= 3.0 and _HAND_BACK.search(_norm(units[e + 1].text)) \
                    and units[e + 1].end - units[e].end <= 10:
                p.end = units[e + 1].end
        p.end += TAIL
        p.end = min(p.end, p.start + MAX_PASSAGE)

    return _merge([p.as_dict() for p in passages])


def _merge(passages: Sequence[dict]) -> List[dict]:
    """Union of overlapping passages (sponsor beats promo), slivers dropped, sorted."""
    merged: List[dict] = []
    for p in sorted((dict(x) for x in passages), key=lambda x: x["start"]):
        if merged and p["start"] <= merged[-1]["end"] + 1.0:
            m = merged[-1]
            m["end"] = max(m["end"], p["end"])
            m["score"] = round(m["score"] + p["score"], 1)
            m["cues"] = sorted(set(m["cues"]) | set(p["cues"]))
            if p["kind"] == "sponsor":
                m["kind"] = "sponsor"
        else:
            merged.append(p)
    return [m for m in merged if m["end"] - m["start"] >= MIN_PASSAGE]


# --------------------------------------------------------------------------- #
# Local LLM layer (Ollama on localhost - nothing leaves the machine)
# --------------------------------------------------------------------------- #
_OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
_LLM_WORDS_PER_CALL = 2200      # transcript words per request (~3-4k tokens)
_LLM_OVERLAP_UNITS = 8          # sentences repeated between requests so a read cut by a boundary is seen whole
_LLM_CALL_TIMEOUT = 240.0
_LLM_TOTAL_BUDGET = 900.0

_LLM_SYSTEM = (
    "You find advertising inside video transcripts. Each line is `[id] mm:ss text`. "
    "Find every passage that is COMMERCIAL COMMUNICATION instead of the video's own content:\n"
    "1. sponsor: a paid or partner promotion of a product, brand, app or service - the whole read, from the first line that "
    "introduces the brand (e.g. 'that's why we love our friends at X', 'this video is sponsored by X', 'enter X') through the "
    "product pitch to the last call to action (promo code, link, discount, free trial, 'go to x.com/name').\n"
    "2. self_promo: the creator promoting their own merch, shop, course, book, newsletter, Patreon, other channels or videos, "
    "or asking to subscribe / follow.\n"
    "Do NOT flag: discussing products, brands or companies as the actual topic of the video (reviews, news, analysis), "
    "ordinary calls like 'let me know in the comments', or the video's normal content. A sponsor read is usually 20-120 seconds.\n"
    'Answer with JSON only: {"segments":[{"start":<first id>,"end":<last id>,"type":"sponsor"|"self_promo"}]}. '
    'Use {"segments":[]} when there is none.'
)


def llm_model() -> Optional[str]:
    """The local model to use, or None (no Ollama, or switched off with CLIPFORGE_SPONSOR_LLM=off).

    ``CLIPFORGE_SPONSOR_LLM`` can name a model; by default the smallest installed one is used.
    """
    setting = os.environ.get("CLIPFORGE_SPONSOR_LLM", "auto").strip()
    if setting.lower() in ("off", "0", "false", "no"):
        return None
    if setting and setting.lower() != "auto":
        return setting
    try:
        import requests

        resp = requests.get(f"{_OLLAMA_URL}/api/tags", timeout=1.5)
        resp.raise_for_status()
        models = [m for m in resp.json().get("models", []) if "embed" not in m.get("name", "").lower()]
        return min(models, key=lambda m: m.get("size", 1 << 62))["name"] if models else None
    except Exception:  # noqa: BLE001 - no Ollama running: fine
        return None


def _mmss(t: float) -> str:
    return f"{int(t // 60):02d}:{int(t % 60):02d}"


def _llm_chunks(units: Sequence["selector._Unit"]) -> List[Tuple[int, int]]:
    """Index ranges [a, b) of about ``_LLM_WORDS_PER_CALL`` words, overlapping a little."""
    chunks, a = [], 0
    while a < len(units):
        b, words = a, 0
        while b < len(units) and (words < _LLM_WORDS_PER_CALL or b - a < 5):
            words += len(units[b].tokens) + 1
            b += 1
        chunks.append((a, b))
        if b >= len(units):
            break
        a = max(a + 1, b - _LLM_OVERLAP_UNITS)
    return chunks


def _parse_llm_segments(raw: str, lo: int, hi: int) -> List[Tuple[int, int, str]]:
    """Validated ``(first id, last id, type)`` triples from the model's JSON answer."""
    match = re.search(r"\{.*\}", raw or "", re.DOTALL)
    if not match:
        return []
    try:
        data = json.loads(match.group(0))
    except ValueError:
        return []
    out = []
    for seg in data.get("segments", []) if isinstance(data, dict) else []:
        try:
            a, b = int(seg["start"]), int(seg["end"])
        except (KeyError, TypeError, ValueError):
            continue
        if b < a:
            a, b = b, a
        a, b = max(a, lo), min(b, hi - 1)
        if a > b:
            continue
        kind = "promo" if "self" in str(seg.get("type", "")).lower() else "sponsor"
        out.append((a, b, kind))
    return out


def detect_llm(transcript: dict) -> Optional[List[dict]]:
    """Passages found by a local LLM reading the transcript, or None if none is available."""
    model = llm_model()
    if not model:
        return None
    units = selector._build_units(transcript)
    if not units:
        return []
    import requests

    started = time.monotonic()
    found: List[dict] = []
    for a, b in _llm_chunks(units):
        if time.monotonic() - started > _LLM_TOTAL_BUDGET:
            break
        lines = "\n".join(f"[{i}] {_mmss(units[i].start)} {units[i].text}" for i in range(a, b))
        resp = requests.post(
            f"{_OLLAMA_URL}/api/chat",
            json={
                "model": model, "stream": False, "think": False, "format": "json",
                "options": {"temperature": 0, "num_ctx": 12288, "num_predict": 400},
                "messages": [{"role": "system", "content": _LLM_SYSTEM}, {"role": "user", "content": lines}],
            },
            timeout=_LLM_CALL_TIMEOUT,
        )
        resp.raise_for_status()
        for first, last, kind in _parse_llm_segments(resp.json().get("message", {}).get("content", ""), a, b):
            start, end = units[first].start, min(units[last].end + TAIL, units[first].start + MAX_PASSAGE)
            found.append({"start": round(start, 2), "end": round(end, 2), "kind": kind, "score": 5.0, "cues": ["llm"]})
    return _merge(found)
