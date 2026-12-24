"""Labels that name another substance than the one that is spoken.

The published transcripts write "inulin" (a dietary fibre) in most places where the speaker says "insulin", and a few
more names were replaced in the same way by a similar one. A model that learns from them writes the wrong substance.
A place is corrected only on the votes of several untrained models, one of them the untrained version of the model that is
trained here. The trained model itself never votes.
"""

import re
from collections import Counter, defaultdict

import jiwer

from .text import SPELLING, normalize

# label -> what is spoken, both as normalize() writes them, and the correct spelling. Found on training and validation clips.
SWAPS = {
    "inulin": ("insulin", "insulin"),
    "corticosteron": ("corticosteroid", "corticosteroid"),
    "cortison": ("cortisol", "cortisol"),
    "lactat": ("lactase", "lactase"),
    "glucagon": ("glucose", "glucose"),
    "homocystin": ("homocystein", "homocysteine"),
    "mesalamin": ("mesalazin", "mesalazine"),
}


def aligned(ref: str, hyp: str) -> list[str | None]:
    """For every word of the normalized reference, the word that a transcript has in its place."""
    r, h = ref.split(), hyp.split()
    out: list[str | None] = [None] * len(r)
    if r and h:
        for c in jiwer.process_words(ref, hyp).alignments[0]:
            if c.type in ("equal", "substitute"):
                for k in range(c.ref_end_idx - c.ref_start_idx):
                    out[c.ref_start_idx + k] = h[c.hyp_start_idx + k]
    return out


def ballots(text: str, hyps: list[str]) -> list[tuple[str, int, int, int]]:
    """Every suspect word: (label, how many times it stood before, votes for the label, votes for the other word)."""
    ref = normalize(text)
    if not set(ref.split()) & set(SWAPS):
        return []
    heard, seen, out = [aligned(ref, normalize(h)) for h in hyps], Counter(), []
    for k, w in enumerate(ref.split()):
        if w in SWAPS:
            out.append((w, seen[w], sum(h[k] == w for h in heard), sum(h[k] == SWAPS[w][0] for h in heard)))
            seen[w] += 1
    return out


def decide(rows: list[tuple[str, str, str, int, int, int]]) -> list[tuple[str, str, int, str]]:
    """rows: (clip, video, label, nth, votes for it, votes against). Returns (clip, label, nth, "keep", "swap" or "unclear").

    Two votes and a majority decide. Where the models hear neither word, or one of them hears the other word and none the
    label, the clear places of the same video decide, if they all agree and there are at least two of them. A vote against
    the video is never overruled: the place is unclear. In a video where the label is right somewhere, both substances are
    spoken of, so nothing is swapped there and a place that would be is unclear.
    """

    def clear(mine: int, other: int) -> str:
        return "swap" if other >= 2 and other > mine else "keep" if mine >= 2 and mine > other else ""

    video = defaultdict(Counter)
    for _, v, w, _, mine, other in rows:
        if c := clear(mine, other):
            video[v, w][c] += 1
    out = []
    for i, v, w, n, mine, other in rows:
        c, near = clear(mine, other), video[v, w]
        if not c and len(near) == 1 and sum(near.values()) >= 2:
            c = next(iter(near))
            if (mine if c == "swap" else other) > 0:
                c = ""
        if c == "swap" and near["keep"]:
            c = ""
        out.append((i, w, n, c or "unclear"))
    return out


def respell(text: str) -> str:
    """Misspelt names as they are usually written. Other accepted spellings, such as "nicotin", stay as they are."""
    fix = {k: v for k, v in SPELLING.items() if k not in ("gam", "gluco", "tỉ")}

    def one(m: re.Match) -> str:
        new = fix.get(m.group(0).lower())
        if not new:
            return m.group(0)
        return new.capitalize() if m.group(0)[0].isupper() else new

    return re.sub(r"[^\W\d_]+", one, text)


def swap(text: str, changes: list[tuple[str, int]]) -> str:
    """The original writing with the named occurrences (label, nth) corrected."""
    want, seen = set(changes), Counter()

    def one(m: re.Match) -> str:
        w = normalize(m.group(0))
        if w not in SWAPS:
            return m.group(0)
        n, seen[w] = seen[w], seen[w] + 1
        if (w, n) not in want:
            return m.group(0)
        want.discard((w, n))
        new = SWAPS[w][1]
        return new.capitalize() if m.group(0)[0].isupper() else new

    out = re.sub(r"[^\W\d_]+", one, text)
    if want:
        raise ValueError(f"not found: {sorted(want)} in {text}")
    return out
