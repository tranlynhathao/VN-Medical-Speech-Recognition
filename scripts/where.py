"""Where models gain or lose words: kinds of error, runaway texts and the clips that weigh most.

python scripts/where.py WORK_DIR SPLIT TABLE.tsv FIRST.jsonl OTHER.jsonl [RATES.json]
"""

import json
import sys
from pathlib import Path

import jiwer
from compare import load_table, need
from report import references

from medasr.heard import cut_text
from medasr.text import is_english, normalize


def count(ref: str, hyp: str) -> dict:
    out = jiwer.process_words(ref, hyp or " ")
    r, h = len(ref.split()), len(hyp.split())
    return {
        "substituted": out.substitutions,
        "left_out": out.deletions,
        "added": out.insertions,
        "runaway": int(h > 1.5 * r + 5),
        "in_runaway": out.insertions if h > 1.5 * r + 5 else 0,
    }


def main(work: str, split: str, table: str, first: str, other: str, save: str = "") -> None:
    refs = {i: r for i, r in references(Path(work)).items() if r["split"] == split}
    absent = load_table(Path(table), refs)
    ref = {
        i: t for i in sorted(refs) if not refs[i]["unclear"] and (t := normalize(cut_text(refs[i]["text"], absent[i])))
    }
    words = sum(len(t.split()) for t in ref.values())
    kinds, rates = {}, []
    for f in (first, other):
        texts = need(Path(f), sorted(refs))
        kinds[f] = {i: count(t, normalize(texts[i])) for i, t in ref.items()}
        total = {k: sum(c[k] for c in kinds[f].values()) for k in next(iter(kinds[f].values()))}
        rates.append({})
        for name, some in (
            ("all English", [i for i in ref if is_english(refs[i]["text"])]),
            ("others", [i for i in ref if not is_english(refs[i]["text"])]),
        ):
            n = sum(len(ref[i].split()) for i in some)
            rates[-1][name] = (
                100 * sum(kinds[f][i][k] for i in some for k in ("substituted", "left_out", "added")) / max(1, n)
            )
            print(f"{Path(f).stem:24} {name}: {len(some)} clips, WER {rates[-1][name]:.2f}%")
        print(f"{Path(f).stem:24}", {k: v if k == "runaway" else f"{100 * v / words:.2f}%" for k, v in total.items()})
    if save:
        Path(save).write_text(json.dumps(dict(zip(("first", "other"), rates, strict=False))))
    wrong = lambda f, i: sum(kinds[f][i][k] for k in ("substituted", "left_out", "added"))  # noqa: E731
    gain = {i: wrong(first, i) - wrong(other, i) for i in ref}
    for name, order in (("worse", sorted(gain, key=gain.get, reverse=True)), ("better", sorted(gain, key=gain.get))):
        print(name, [(i, f"{gain[i]:+d} of {len(ref[i].split())} words") for i in order[:6]])
    videos = {}
    for i, g in gain.items():
        videos[refs[i]["video"]] = videos.get(refs[i]["video"], 0) + g
    print(
        "videos better",
        sum(v < 0 for v in videos.values()),
        "worse",
        sum(v > 0 for v in videos.values()),
        "same",
        sum(v == 0 for v in videos.values()),
        "| heaviest",
        sorted(videos.items(), key=lambda x: -abs(x[1]))[:5],
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
