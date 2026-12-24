"""Find labels that name another substance than the one that is spoken, on the evidence of the untrained models.

python repair_labels.py WORK_DIR OUT.tsv --heard A.jsonl [B.jsonl ...] [--heard ...]
    One --heard for every model, with all its transcripts. Writes once: clip, label, how many times it stood before in
    the clip, and keep, swap or unclear. report.references() applies OUT.tsv when it is WORK_DIR/meta/repairs.tsv.
"""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from report import published

from medasr.repair import ballots, decide


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    a.add_argument("work", type=Path)
    a.add_argument("out", type=Path)
    a.add_argument("--heard", type=Path, nargs="+", action="append", required=True)
    a = a.parse_args()
    if a.out.exists():
        raise SystemExit(f"{a.out} is already fixed")
    models = [
        {r["id"]: r["text"] for p in files for r in map(json.loads, p.read_text(encoding="utf-8").splitlines())}
        for files in a.heard
    ]
    refs, rows = published(a.work), []
    for i, r in sorted(refs.items()):
        if all(i in m for m in models):
            rows += [(i, r["video"], *b) for b in ballots(r["text"], [m[i] for m in models])]
    found = decide(rows)
    text = "".join(f"{i}\t{w}\t{n}\t{c}\n" for i, w, n, c in found)
    a.out.write_text(text, encoding="utf-8")
    a.out.with_suffix(".tsv.sha256").write_text(f"{hashlib.sha256(text.encode()).hexdigest()}  {a.out.name}\n")
    count = Counter((refs[i]["split"], w, c) for i, w, _, c in found)
    for (s, w, c), n in sorted(count.items()):
        print(f"{s:6} {w:14} {c:8} {n}")


if __name__ == "__main__":
    main()
