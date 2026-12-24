"""Word error rate, error rate on the medical terms, and paired intervals that resample whole videos."""

import re

import jiwer
import numpy as np

from .text import normalize


def term_positions(ref: list[str], terms: list[str]) -> list[list[int]]:
    """Places in the reference where each listed term stands. A listed stem also matches its longer spelling."""
    found = []
    for term in terms:
        want = normalize(term).split()
        for i in range(len(ref) - len(want) + 1 if want else 0):
            if all(
                r == w or (len(w) >= 4 and r.startswith(w)) for r, w in zip(ref[i : i + len(want)], want, strict=False)
            ):
                span = list(range(i, i + len(want)))
                if not any(set(span) & set(f) for f in found):
                    found.append(span)
    return found


def score_row(ref: str, hyp: str, terms: str) -> dict:
    """Counts for one recording.

    Many recordings stop in the middle of their last word while the reference still has it. The "heard" counts leave
    out the last reference word, and anything written after the word before it, for every model alike.
    """
    r, h = normalize(ref), normalize(hyp)
    words = r.split()
    out = jiwer.process_words(r, h if h else " ")
    chunks = out.alignments[0]
    wrong = {i for c in chunks if c.type in ("substitute", "delete") for i in range(c.ref_start_idx, c.ref_end_idx)}
    last = len(words) - 1
    added = sum(c.hyp_end_idx - c.hyp_start_idx for c in chunks if c.type == "insert" and c.ref_start_idx < last)
    spans = term_positions(words, re.split(r"\s*;\s*", terms))
    split = {
        c.ref_start_idx for c in chunks if c.type == "insert"
    }  # a word was written just before this reference word
    inside = {i for s in spans for i in s}
    return {
        "words": len(words),
        "errors": out.substitutions + out.deletions + out.insertions,
        "heard_words": last,
        "heard_errors": len(wrong - {last}) + added,
        "last_missing": int(any(c.type == "delete" and c.ref_end_idx == last + 1 for c in chunks)),
        "clips": 1,
        "term_words": len(inside),
        "term_word_errors": len(inside & wrong),
        "terms": len(spans),
        "terms_right": sum(not (set(s) & wrong or set(s[1:]) & split) for s in spans),
    }


RATES = {
    "wer": ("errors", "words"),
    "heard_wer": ("heard_errors", "heard_words"),
    "last_missing": ("last_missing", "clips"),
    "term_wer": ("term_word_errors", "term_words"),
    "terms_right": ("terms_right", "terms"),
}


def summary(rows: list[dict]) -> dict:
    return {k: sum(r[a] for r in rows) / max(1, sum(r[b] for r in rows)) for k, (a, b) in RATES.items()}


def paired_interval(
    a: list[dict], b: list[dict], groups: list[str], rate: str, draws: int = 10000, seed: int = 0
) -> tuple:
    """Rate of a minus rate of b with a 95% interval; groups (videos) are drawn, not single sentences."""
    num, den = RATES[rate]
    ids = {g: i for i, g in enumerate(dict.fromkeys(groups))}
    sums = np.zeros((len(ids), 3))
    for x, y, g in zip(a, b, groups, strict=True):
        sums[ids[g]] += (x[num], y[num], x[den])
    pick = np.random.default_rng(seed).integers(0, len(ids), (draws, len(ids)))
    t = sums[pick].sum(axis=1)
    d = (t[:, 0] - t[:, 1]) / t[:, 2]
    s = sums.sum(axis=0)
    return (s[0] - s[1]) / s[2], *np.percentile(d, [2.5, 97.5])
