"""Does a model write one substance for another, or lose names that the untrained model heard?

python substances.py WORK_DIR SPLIT TABLE.tsv OURS.jsonl UNTRAINED.jsonl [OTHER.jsonl ...] [--json OUT.json]

For the names that the published labels had mixed up: places, places written right, and places "confused", where the
corrected label says insulin and the model writes inulin, or the other way round. For all other medical names: the ones
that OURS writes right in at least WORSE fewer places than UNTRAINED. "safe" is the condition for showing OURS to anyone.
"""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

from compare import load_table, need
from report import references

from medasr.heard import cut_text
from medasr.repair import SWAPS, aligned
from medasr.text import normalize

ONE_DRUG = {"mesalamin"}  # mesalamine and mesalazine are two names of one drug
PARTNER = {a: b for a, (b, _) in SWAPS.items() if a not in ONE_DRUG}
PARTNER |= {b: a for a, b in PARTNER.items()}
CONFUSED = 2  # places; the untrained model does it once in 97 on validation
WORSE, SHARE = 3, 0.2  # a name that loses this many places is listed, and blocks when that is this share of its places


def count(refs: dict[str, str], texts: dict[str, str], names: set[str]) -> dict[str, Counter]:
    out = {"places": Counter(), "right": Counter(), "confused": Counter()}
    for i, text in refs.items():
        ref = normalize(text)
        for w, h in zip(ref.split(), aligned(ref, normalize(texts[i])), strict=True):
            if w in PARTNER or w in names:
                out["places"][w] += 1
                out["right"][w] += h == w
                out["confused"][w] += h == PARTNER.get(w, "")
    return out


def judge(ours: dict[str, Counter], base: dict[str, Counter]) -> dict:
    """The untrained model is the floor: names of the mixed-up pairs, insulin alone, and every other medical name."""
    places, right = ours["places"], lambda c: sum(c["right"][w] for w in PARTNER)
    lost = {w: base["right"][w] - ours["right"][w] for w in places}
    worse = [
        {
            "name": w,
            "places": places[w],
            "ours": ours["right"][w],
            "untrained": base["right"][w],
            "blocks": n >= SHARE * places[w],
        }
        for w, n in sorted(lost.items(), key=lambda x: -x[1])
        if n >= WORSE
    ]
    out = {
        "places": sum(places[w] for w in PARTNER),
        "confused": sum(ours["confused"].values()),
        "confused_untrained": sum(base["confused"].values()),
        "right": right(ours),
        "right_untrained": right(base),
        "insulin": [ours["right"]["insulin"], base["right"]["insulin"], places["insulin"]],
        "worse": worse,
    }
    out["safe"] = (
        out["confused"] <= CONFUSED
        and out["right"] >= out["right_untrained"]
        and out["insulin"][0] >= out["insulin"][1]
        and not any(w["blocks"] for w in worse)
    )
    return out


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    a.add_argument("work", type=Path)
    a.add_argument("split")
    a.add_argument("table", type=Path)
    a.add_argument("files", type=Path, nargs="+")
    a.add_argument("--json", type=Path)
    a = a.parse_args()
    refs = {i: r for i, r in references(a.work).items() if r["split"] == a.split}
    absent = load_table(a.table, refs)
    text = {i: t for i, r in sorted(refs.items()) if not r["unclear"] and (t := cut_text(r["text"], absent[i]))}
    names = {
        w
        for r in refs.values()
        for t in re.split(r"\s*;\s*", r["terms"])
        for w in normalize(t).split()
        if len(w) >= 4 and w.isascii()
    }
    counts = [count(text, need(p, sorted(refs)), names) for p in a.files]
    for p, c in zip(a.files, counts, strict=True):
        print(json.dumps({"file": p.stem, **judge(c, counts[1])}, ensure_ascii=False))
    if a.json:
        a.json.write_text(
            json.dumps(judge(counts[0], counts[1]), ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    main()
