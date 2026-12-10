"""Synthetic transcripts for selector tests."""


def make_transcript(sentences, wps=2.6, gap=0.3):
    """Build a Whisper-shaped transcript (words + segments) from plain sentences."""
    t = 0.0
    words, segments = [], []
    for k, sentence in enumerate(sentences):
        seg_start = t
        for token in sentence.split():
            step = 1.0 / wps
            words.append({"word": token, "start": round(t, 3), "end": round(t + step * 0.9, 3)})
            t += step
        segments.append({"id": k, "start": round(seg_start, 3), "end": round(t, 3), "text": sentence})
        t += gap
    return {"language": "en", "duration": round(t, 3), "words": words, "segments": segments}


INTRO = [
    "Hey guys welcome back to the channel and thanks for being here today.",
    "In this video we are going to talk about a few things that came up.",
    "Before we start please make sure you like and subscribe to the channel.",
    "Um so yeah basically it is kind of a long story you know.",
] * 2

BORING = [
    "Um so yeah it is basically just a thing that happens sometimes you know.",
    "Like I mean it is kind of hard to say exactly what it was really.",
    "Uh so anyway that is basically what happened in the end I guess.",
]

HOOK_MONEY = [
    "Why do most people never save any money at all?",
    "Because they make one huge mistake in the first 30 days of every month.",
    "They spend first and save whatever is left, and there is never anything left.",
    "The fix takes 5 minutes and it changed my savings by 4000 dollars last year.",
    "I moved 20 percent of my salary into a separate account on payday, automatically.",
    "After 3 months I stopped even noticing that the money was gone from my spending.",
    "Your budget is not the problem, your order of operations is the real problem.",
    "Pay yourself first, then build your whole life around the money that remains.",
]

OUTRO = [
    "Thanks for watching and see you in the next one everybody.",
    "Do not forget to subscribe and hit the bell and check the link in the description.",
    "This video was sponsored by a company that you should really use code SAVE for.",
] * 2
