"""Compare transcripts on the words that are in the recordings, with paired intervals over videos.

python compare.py freeze WORK_DIR SPLIT TABLE.tsv --absent-from A.jsonl B.jsonl ...
    Write once how many words at the end of each reference no untrained model heard. Prints no score.
python compare.py score WORK_DIR SPLIT TABLE.tsv FIRST.jsonl [OTHER.jsonl ...] [--by video|group] [--json OUT.json]
    Score every file on the same words and compare FIRST with each of the others. "group" draws whole channels.
"""

import argparse
import hashlib
import json
from pathlib import Path

from report import references

from medasr.heard import absent_words, cut_text
from medasr.score import paired_interval, score_row, summary


def read(path: Path) -> dict[str, str]:
    return {r["id"]: r["text"] for r in map(json.loads, path.read_text(encoding="utf-8").splitlines())}


def need(path: Path, ids: list[str]) -> dict[str, str]:
    texts = read(path)
    if missing := [i for i in ids if i not in texts]:
        raise SystemExit(f"{path} lacks {len(missing)} clips, for example {missing[0]}")
    return texts


def freeze(refs: dict, table: Path, files: list[Path]) -> None:
    if table.exists():
        raise SystemExit(f"{table} is already fixed")
    basis = [need(p, sorted(refs)) for p in files]
    text = "".join(f"{i}\t{absent_words(refs[i]['text'], [b[i] for b in basis])}\n" for i in sorted(refs))
    table.write_text(text, encoding="utf-8")
    digest = hashlib.sha256(text.encode()).hexdigest()
    table.with_suffix(".tsv.sha256").write_text(f"{digest}  {table.name}\n")
    print(
        json.dumps(
            {
                "clips": len(refs),
                "absent_words": sum(int(x.split("\t")[1]) for x in text.splitlines()),
                "sha256": digest,
            }
        )
    )


def load_table(table: Path, refs: dict) -> dict[str, int]:
    raw = table.read_bytes()
    if hashlib.sha256(raw).hexdigest() != table.with_suffix(".tsv.sha256").read_text().split()[0]:
        raise SystemExit(f"{table} is not the table that was fixed")
    absent = {i: int(n) for i, n in (x.split("\t") for x in raw.decode().splitlines())}
    if set(absent) != set(refs):
        raise SystemExit(f"{table} is for other clips")
    return absent


def score(refs: dict, absent: dict[str, int], files: list[Path], by: str) -> dict:
    ids = sorted(refs)
    cut = {i: cut_text(refs[i]["text"], absent[i]) for i in ids}
    kept = [
        i for i in ids if cut[i] and not refs[i].get("unclear")
    ]  # a label that may name another substance judges nobody
    if len({p.stem for p in files}) < len(files):
        raise SystemExit("two files have the same name, so their scores would be mixed up")
    views = {"in_recording": (kept, cut), "published": (ids, {i: refs[i]["published"] for i in ids})}
    out = {
        "clips": len(ids),
        "clips_with_words_left": len(kept),
        "absent_words": sum(absent.values()),
        "drawn_by": by,
        "models": {},
        "differences": [],
    }
    for view, (which, text) in views.items():
        rows = {}
        for p in files:
            h = need(p, ids)
            terms = "published_terms" if view == "published" else "terms"
            rows[p.stem] = [score_row(text[i], h[i], refs[i][terms]) for i in which]
            out["models"].setdefault(p.stem, {})[view] = {
                k: summary(rows[p.stem])[k] for k in ("wer", "term_wer", "terms_right")
            }
            out["models"][p.stem][view]["terms"] = sum(r["terms"] for r in rows[p.stem])
        first, *others = rows
        for o in others:
            for rate in ("wer", "terms_right"):
                d, lo, hi = paired_interval(rows[first], rows[o], [refs[i][by] for i in which], rate)
                out["differences"].append(
                    {
                        "first": first,
                        "other": o,
                        "view": view,
                        "rate": rate,
                        "points": 100 * d,
                        "low": 100 * lo,
                        "high": 100 * hi,
                    }
                )
    return out


def show(r: dict) -> None:
    print(f"{r['clips']} clips, {r['absent_words']} absent words")
    for name, v in r["models"].items():
        a, b = v["in_recording"], v["published"]
        print(
            f"{name:26} in the recording: WER {a['wer']:.2%}, terms right {a['terms_right']:.2%} of {a['terms']} | "
            f"published labels: WER {b['wer']:.2%}, terms right {b['terms_right']:.2%} of {b['terms']}"
        )
    for d in r["differences"]:
        print(
            f"  {d['first']} minus {d['other']}, {d['view']}, {d['rate']}: {d['points']:+.2f} points ({d['low']:+.2f} to {d['high']:+.2f})"
        )


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    a.add_argument("do", choices=("freeze", "score"))
    a.add_argument("work", type=Path)
    a.add_argument("split")
    a.add_argument("table", type=Path)
    a.add_argument("files", type=Path, nargs="*")
    a.add_argument("--absent-from", type=Path, nargs="+")
    a.add_argument("--by", choices=("video", "group"), default="video")
    a.add_argument("--json", type=Path)
    a = a.parse_args()
    refs = {k: r for k, r in references(a.work).items() if r["split"] == a.split}
    if a.do == "freeze":
        return freeze(refs, a.table, a.absent_from)
    result = score(refs, load_table(a.table, refs), a.files, a.by)
    show(result)
    if a.json:
        a.json.write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
