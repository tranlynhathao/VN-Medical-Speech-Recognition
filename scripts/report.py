"""Score one or more transcript files against the split table.

Usage: python report.py WORK_DIR OUT.jsonl [OUT2.jsonl ...] [--show N]
"""

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

from medasr.repair import SWAPS, swap
from medasr.score import score_row, summary

FOLDER = {"train": "train", "valid": "validation", "test": "test", "hard": "hard"}


def published(work: Path) -> dict:
    with open(work / "meta" / "split.csv") as f:
        return {f"{FOLDER[r['official']]}/{r['id'].split('/')[1]}": r for r in csv.DictReader(f)}


def references(work: Path) -> dict:
    """The labels, with the substances corrected that meta/repairs.tsv names. "published" and "published_terms" keep the original."""
    refs = published(work)
    changes, unclear, table = defaultdict(list), set(), work / "meta" / "repairs.tsv"
    if table.exists():
        raw = table.read_bytes()
        if hashlib.sha256(raw).hexdigest() != table.with_suffix(".tsv.sha256").read_text().split()[0]:
            raise SystemExit(f"{table} is not the table that was fixed")
        for i, word, nth, what in (x.split("\t") for x in raw.decode().splitlines()):
            if what == "swap":
                changes[i].append((word, int(nth)))
            elif what == "unclear":
                unclear.add(i)
    for i, r in refs.items():
        r |= {"published": r["text"], "published_terms": r["terms"], "unclear": i in unclear}
        if i in changes:
            r["text"] = swap(r["text"], changes[i])
            r["terms"] += "".join(f"; {SWAPS[w][1]}" for w in {w for w, _ in changes[i]})
    return refs


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("work", type=Path)
    a.add_argument("files", type=Path, nargs="+")
    a.add_argument("--show", type=int, default=0)
    a = a.parse_args()
    refs = references(a.work)
    for path in a.files:
        hyps = [json.loads(x) for x in path.read_text().splitlines()]
        rows = [score_row(refs[h["id"]]["text"], h["text"], refs[h["id"]]["terms"]) for h in hyps]
        s = summary(rows)
        print(
            f"{path.stem:28} {len(rows):5} clips  WER {s['wer']:.2%}  without last word {s['heard_wer']:.2%}  "
            f"last word missing {s['last_missing']:.0%}  term-word errors {s['term_wer']:.2%}  terms right {s['terms_right']:.2%}"
        )
        for h in hyps[: a.show]:
            print("   ref:", refs[h["id"]]["text"], "\n   got:", h["text"])


if __name__ == "__main__":
    main()
