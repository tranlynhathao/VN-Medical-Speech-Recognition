"""How much of a reference is really in its recording.

The recordings were cut at whole seconds, so many stop before the reference does. The end of a reference counts as
absent when every untrained model leaves it out completely. A word that a model writes wrongly is present.
"""

import jiwer

from .text import normalize


def missing_tail(ref: str, hyp: str) -> int:
    """Number of last reference words with nothing against them in the transcript."""
    r, h = normalize(ref), normalize(hyp)
    if not h:
        return len(r.split())
    last = jiwer.process_words(r, h).alignments[0][-1]
    return last.ref_end_idx - last.ref_start_idx if last.type == "delete" else 0


def absent_words(ref: str, hyps: list[str]) -> int:
    return min(missing_tail(ref, h) for h in hyps)


def cut_text(text: str, absent: int) -> str:
    """The original writing without its last `absent` normalized words. Returns "" when nothing would be left."""
    if not absent:
        return text
    keep = len(normalize(text).split()) - absent
    parts = text.split()
    while parts and len(normalize(" ".join(parts)).split()) > keep:
        parts.pop()
    return " ".join(parts).rstrip(" ,;:-(\"'")
