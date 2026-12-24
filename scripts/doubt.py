"""How well "the model was not sure of this word" finds the words that are wrong.

python doubt.py WORK_DIR SPLIT TABLE.tsv BROWSER.jsonl [--below 0.3 0.4 0.5 0.6 0.7] [--json OUT.json]
    BROWSER.jsonl comes from web/tools/transcribe.mjs. TABLE.tsv holds the reference words that are not in the recordings.
"""

import argparse
import json
from pathlib import Path

import jiwer
from compare import load_table
from report import references

from medasr.heard import cut_text
from medasr.text import normalize


def judge(reference: str, words: list[str]) -> list[bool] | None:
    """For every written word: is it wrong? None when the words do not normalize one by one to the same text."""
    owner, tokens = [], []
    for i, w in enumerate(words):
        for t in normalize(w).split():
            owner.append(i)
            tokens.append(t)
    if tokens != normalize(" ".join(words)).split():
        return None
    wrong = [False] * len(words)
    if not tokens:
        return wrong
    for c in jiwer.process_words(normalize(reference), " ".join(tokens)).alignments[0]:
        if c.type in ("substitute", "insert"):
            for k in range(c.hyp_start_idx, c.hyp_end_idx):
                wrong[owner[k]] = True
    return wrong


def table(rows: list[tuple[bool, float]], limits: list[float]) -> list[dict]:
    """rows: (wrong, how sure). For each limit: share of all words marked, share of marked words that are wrong, share of wrong words marked."""
    bad = sum(w for w, _ in rows)
    out = []
    for limit in limits:
        marked = [w for w, s in rows if s < limit]
        out.append(
            {
                "below": limit,
                "marked": len(marked) / len(rows),
                "marked_that_are_wrong": sum(marked) / max(1, len(marked)),
                "wrong_that_are_marked": sum(marked) / max(1, bad),
            }
        )
    return out


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    a.add_argument("work", type=Path)
    a.add_argument("split")
    a.add_argument("table", type=Path)
    a.add_argument("browser", type=Path)
    a.add_argument("--below", type=float, nargs="+", default=[0.3, 0.4, 0.5, 0.6, 0.7, 0.8])
    a.add_argument("--json", type=Path)
    a = a.parse_args()
    refs = {k: r for k, r in references(a.work).items() if r["split"] == a.split}
    absent = load_table(a.table, refs)
    rows, left_out, unsure_unknown = [], 0, 0
    for line in a.browser.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        reference = cut_text(refs[r["id"]]["text"], absent[r["id"]])
        wrong = judge(reference, [w[0] for w in r["words"]]) if reference else None
        if wrong is None:
            left_out += 1
            continue
        unsure_unknown += sum(w[3] is None for w in r["words"])
        rows += [(b, w[3]) for b, w in zip(wrong, r["words"], strict=True) if w[3] is not None]
    out = {
        "words": len(rows),
        "wrong": sum(w for w, _ in rows),
        "clips_left_out": left_out,
        "words_without_a_value": unsure_unknown,
        "limits": table(rows, a.below),
    }
    print(json.dumps(out, indent=1))
    if a.json:
        a.json.write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
