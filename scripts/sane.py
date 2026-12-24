"""Stop when a model writes nothing or nonsense on this GPU: half precision can overflow without an error.

python sane.py WORK_DIR TEXTS.jsonl [MORE.jsonl ...] [--blank 0.1] [--wer 0.6] [--like OTHER_MACHINE.jsonl --within 0.003]
"""

import argparse
import json
from pathlib import Path

from report import references

from medasr.score import score_row, summary


def read(path: Path) -> dict[str, str]:
    return {r["id"]: r["text"] for r in map(json.loads, path.read_text(encoding="utf-8").splitlines())}


def error_rate(texts: dict[str, str], refs: dict) -> float:
    return summary([score_row(refs[i]["text"], t, refs[i]["terms"]) for i, t in texts.items()])["wer"]


def main(argv=None) -> None:
    a = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    a.add_argument("work", type=Path)
    a.add_argument("files", type=Path, nargs="+")
    a.add_argument("--blank", type=float, default=0.1, help="largest share of clips without a word")
    a.add_argument("--wer", type=float, default=0.6)
    a.add_argument("--like", type=Path, help="the same model's texts from another machine")
    a.add_argument("--within", type=float, default=0.003, help="largest difference in word error rate from --like")
    a = a.parse_args(argv)
    refs, bad = references(a.work), []
    for path in a.files:
        texts = read(path)
        blank, wer = sum(not t.strip() for t in texts.values()) / len(texts), error_rate(texts, refs)
        row = {"file": path.name, "clips": len(texts), "blank": round(blank, 3), "wer": round(wer, 4)}
        wrong = blank > a.blank or wer > a.wer
        if a.like:
            other = read(a.like)
            row["elsewhere"] = round(error_rate({i: other[i] for i in texts}, refs), 4)
            wrong |= abs(wer - row["elsewhere"]) > a.within
        print(json.dumps(row), flush=True)
        if wrong:
            bad.append(path.name)
    if bad:
        raise SystemExit(f"not usable on this GPU: {bad}")


if __name__ == "__main__":
    main()
