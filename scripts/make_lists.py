"""Write the lists that training and transcription read.

python make_lists.py sample WORK_DIR SHARE SEED OUT.tsv
    About SHARE of the training clips, drawn as whole videos. Columns: id, seconds.
python make_lists.py labels WORK_DIR CLIPS.tsv OUT_DIR NAME --absent-from A.jsonl B.jsonl ...
    OUT_DIR/NAME_full.tsv with the corrected labels (see repair_labels.py) and OUT_DIR/NAME_cut.tsv without the words
    that no untrained model heard at the end. Both hold the same clips: near-silent clips, clips with an unclear label
    and clips with no word left are dropped from both.
python make_lists.py check WORK_DIR LIST.tsv [LIST.tsv ...]
    Stops unless every label in the lists is the corrected one, whole or without its last words.
python make_lists.py repeat-english LIST.tsv OUT.tsv TIMES
    The same list with every all-English clip in it TIMES times: they are so few that a model forgets the language.
"""

import argparse
import json
import random
from pathlib import Path

from report import references

from medasr.heard import absent_words, cut_text
from medasr.repair import respell
from medasr.text import is_english

QUIET = 0.01  # peak of the samples


def clips(path: Path) -> list[tuple[str, str]]:
    return [tuple(x.split("\t")[:2]) for x in path.read_text(encoding="utf-8").splitlines()]


def draw_videos(rows: list[tuple[str, str]], video: dict[str, str], share: float, seed: int) -> list[tuple[str, str]]:
    """Whole videos in random order until `share` of the clips is reached."""
    names = sorted({video[i] for i, _ in rows})
    random.Random(seed).shuffle(names)
    size, chosen, total = {}, set(), 0
    for i, _ in rows:
        size[video[i]] = size.get(video[i], 0) + 1
    for n in names:
        if total >= share * len(rows):
            break
        chosen.add(n)
        total += size[n]
    return [r for r in rows if video[r[0]] in chosen]


def is_corrected(label: str, corrected: str) -> bool:
    """The label is written as the corrected text is, up to its end or to an earlier word."""
    want, got = respell(corrected).split(), label.split()
    return bool(got) and [w.rstrip(".,;:!?") for w in got] == [w.rstrip(".,;:!?") for w in want[: len(got)]]


def peaks(work: Path) -> dict[str, float]:
    return {
        f"{p.name.split('-')[0]}/{r['id']}": r["peak"]
        for p in (work / "flac").glob("*.json")
        for r in json.loads(p.read_text())
    }


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = a.add_subparsers(dest="do", required=True)
    s = sub.add_parser("sample")
    for name, kind in (("work", Path), ("share", float), ("seed", int), ("out", Path)):
        s.add_argument(name, type=kind)
    b = sub.add_parser("labels")
    for name, kind in (("work", Path), ("clips", Path), ("out", Path), ("name", str)):
        b.add_argument(name, type=kind)
    b.add_argument("--absent-from", type=Path, nargs="+", required=True)
    c = sub.add_parser("check")
    c.add_argument("work", type=Path)
    c.add_argument("lists", type=Path, nargs="+")
    e = sub.add_parser("repeat-english")
    for name, kind in (("list", Path), ("out", Path), ("times", int)):
        e.add_argument(name, type=kind)
    a = a.parse_args()
    if a.do == "repeat-english":
        rows = a.list.read_text(encoding="utf-8").splitlines(True)
        english = [r for r in rows if is_english(r.rstrip("\n").split("\t")[2])]
        a.out.write_text("".join(rows + english * (a.times - 1)), encoding="utf-8")
        print(
            json.dumps(
                {"clips": len(rows), "english": len(english), "written": len(rows) + len(english) * (a.times - 1)}
            )
        )
        return
    refs = references(a.work)
    if a.do == "check":
        for p in a.lists:
            rows = [x.split("\t") for x in p.read_text(encoding="utf-8").splitlines()]
            old = [i for i, _, text in rows if refs[i]["unclear"] or not is_corrected(text, refs[i]["text"])]
            print(json.dumps({"list": p.name, "clips": len(rows), "not_corrected": len(old)}))
            if old or not rows:
                raise SystemExit(f"{p} does not hold the corrected labels: {old[:3]}")
        return
    if a.do == "sample":
        rows = clips(a.work / "meta" / "train_nonempty.tsv")
        got = draw_videos(rows, {i: refs[i]["video"] for i, _ in rows}, a.share, a.seed)
        a.out.write_text("".join(f"{i}\t{s}\n" for i, s in got), encoding="utf-8")
        print(
            json.dumps(
                {
                    "clips": len(got),
                    "videos": len({refs[i]["video"] for i, _ in got}),
                    "hours": round(sum(float(s) for _, s in got) / 3600, 2),
                }
            )
        )
        return
    heard = [
        {r["id"]: r["text"] for r in map(json.loads, p.read_text(encoding="utf-8").splitlines())} for p in a.absent_from
    ]
    peak, full, cut, gone, words = peaks(a.work), [], [], 0, 0
    for i, sec in clips(a.clips):
        text = " ".join(refs[i]["text"].split())
        n = absent_words(text, [h[i] for h in heard])
        kept = cut_text(text, n)
        if peak[i] < QUIET or not kept or refs[i]["unclear"]:
            gone += 1
            continue
        words += n
        full.append(f"{i}\t{sec}\t{respell(text)}\n")
        cut.append(f"{i}\t{sec}\t{respell(kept)}\n")
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / f"{a.name}_full.tsv").write_text("".join(full), encoding="utf-8")
    (a.out / f"{a.name}_cut.tsv").write_text("".join(cut), encoding="utf-8")
    print(json.dumps({"clips": len(full), "dropped": gone, "words_cut": words}))


if __name__ == "__main__":
    main()
