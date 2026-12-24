"""Score test and hard once, all models together, and read the result off the table that was fixed beforehand.

python scripts/final_score.py WORK_DIR OUT_DIR OURS.jsonl ORIGINAL.jsonl LARGER.jsonl --lock LOCK.json
    LOCK.json maps files to SHA-256. Nothing is scored unless every file is as it was locked, every transcript is complete
    and OUT_DIR is new.
python scripts/final_score.py WORK_DIR OUT_DIR OURS.jsonl ORIGINAL.jsonl LARGER.jsonl --rehearse
    The same steps on the validation clips, in the place of both sets.
"""

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

from compare import load_table, need
from report import references
from substances import count as count_names
from substances import judge
from where import count

from medasr.heard import cut_text
from medasr.text import is_english, normalize

HERE = Path(__file__).resolve().parent
CONFUSED_MORE, ENGLISH_LOSS = 2, 10.0  # places over both sets; points of WER on clips wholly in English


def locked(lock: Path) -> None:
    for name, want in json.loads(lock.read_text()).items():
        with open(name, "rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != want:
                raise SystemExit(f"{name} has changed since it was locked")


def english(work: Path, sets: list[tuple[str, Path]], files: list[Path]) -> dict:
    """WER on the clips wholly in English, both sets together."""
    wrong, words, clips, texts = [0] * len(files), 0, 0, [need(f, []) for f in files]
    every = references(work)
    for split, table in sets:
        refs = {i: r for i, r in every.items() if r["split"] == split}
        absent = load_table(table, refs)
        for i, r in refs.items():
            ref = normalize(cut_text(r["text"], absent[i]))
            if r["unclear"] or not ref or not is_english(r["text"]):
                continue
            clips, words = clips + 1, words + len(ref.split())
            for k, t in enumerate(texts):
                c = count(ref, normalize(t[i]))
                wrong[k] += c["substituted"] + c["left_out"] + c["added"]
    return {
        "clips": clips,
        "words": words,
        "wer": {f.stem: 100 * w / max(1, words) for f, w in zip(files, wrong, strict=True)},
    }


def names_kept(work: Path, sets: list[tuple[str, Path]], ours: Path, original: Path) -> dict:
    """The safety rule of substances.py on both sets together: a name in few clips of each set still counts."""
    every, both = references(work), []
    for file in (ours, original):
        total, said = None, need(file, [])
        for split, table in dict(sets).items():
            refs = {i: r for i, r in every.items() if r["split"] == split}
            absent = load_table(table, refs)
            text = {i: t for i, r in sorted(refs.items()) if not r["unclear"] and (t := cut_text(r["text"], absent[i]))}
            names = {
                w
                for r in every.values()
                if r["split"] in dict(sets)
                for t in re.split(r"\s*;\s*", r["terms"])
                for w in normalize(t).split()
                if len(w) >= 4 and w.isascii()
            }
            c = count_names(text, said, names)
            total = c if total is None else {k: total[k] + c[k] for k in c}
        both.append(total)
    return judge(*both)


def interval(result: dict, other: str, rate: str) -> tuple[float, float, float]:
    d = next(x for x in result["differences"] if (x["other"], x["view"], x["rate"]) == (other, "in_recording", rate))
    return d["points"], d["low"], d["high"]


def decide(test: dict, substances: list[dict], eng: dict, names: dict) -> dict:
    """The rows of the table, from the top; then what may be written."""
    more = sum(s["confused"] - s["confused_untrained"] for s in substances)
    _, low, high = interval(test, "original_4bit", "wer")
    lost = eng["wer"]["ours_4bit"] - eng["wer"]["original_4bit"]
    row = 1 if more > CONFUSED_MORE or not names["safe"] else 2 if high < 0 else 4 if low > 0 else 3
    return {
        "row": row,
        "confused_more_than_original": more,
        "names_safe": names["safe"],
        "names_lost": names["worse"],
        "english_points_lost": lost,
        "show_on_page": row == 2 and lost <= ENGLISH_LOSS,
        "may_say_terms_better": interval(test, "original_4bit", "terms_right")[1] > 0,
        "may_say_better_than_larger": all(interval(test, o, "wer")[2] < 0 for o in ("larger", "larger_unlooped")),
    }


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    a.add_argument("work", type=Path)
    a.add_argument("out", type=Path)
    a.add_argument("files", type=Path, nargs=3, metavar="TRANSCRIPTS")
    how = a.add_mutually_exclusive_group(required=True)
    how.add_argument("--lock", type=Path)
    how.add_argument("--rehearse", action="store_true")
    a = a.parse_args()
    if a.out.exists():
        raise SystemExit(f"{a.out} exists: test and hard are scored once")
    if a.lock:
        locked(a.lock)
    splits = ("valid", "valid") if a.rehearse else ("test", "hard")
    ids = {i for i, r in references(a.work).items() if r["split"] in splits}
    for f in a.files:
        got = [json.loads(line)["id"] for line in f.read_text(encoding="utf-8").splitlines()]
        if len(got) != len(set(got)) or set(got) != ids:
            raise SystemExit(f"{f}: {len(got)} transcripts for {len(ids)} clips; nothing was scored")
    a.out.mkdir(parents=True)
    files = [a.out / f"{n}.jsonl" for n in ("ours_4bit", "original_4bit", "larger", "larger_unlooped")]
    for source, target in zip(a.files, files, strict=False):
        shutil.copyfile(source, target)
    subprocess.run(["node", HERE.parent / "web/tools/unloop.mjs", files[2], files[3]], check=True)
    sets = [(s, a.work / f"meta/absent_{s}.tsv") for s in splits]
    results, substances = [], []
    for place, (split, table) in zip(("test", "hard"), sets, strict=True):
        for name, *cmd in (
            (place, "compare.py", "score", a.work, split, table, *files, "--json", a.out / f"{place}.json"),
            (
                f"{place}_by_channel",
                "compare.py",
                "score",
                a.work,
                split,
                table,
                *files,
                "--by",
                "group",
                "--json",
                a.out / f"{place}_by_channel.json",
            ),
            (f"{place}_where", "where.py", a.work, split, table, *files[:2], a.out / f"{place}_where.json"),
            (
                f"{place}_substances",
                "substances.py",
                a.work,
                split,
                table,
                *files,
                "--json",
                a.out / f"{place}_substances.json",
            ),
        ):
            done = subprocess.run([sys.executable, HERE / cmd[0], *map(str, cmd[1:])], capture_output=True, text=True)
            (a.out / f"{name}.log").write_text(done.stdout + done.stderr)
            if done.returncode:
                raise SystemExit(f"{name} stopped: {done.stderr[-600:]}")
        results.append(json.loads((a.out / f"{place}.json").read_text()))
        substances.append(json.loads((a.out / f"{place}_substances.json").read_text()))
    eng = english(a.work, sets, files)
    names = names_kept(a.work, sets, files[0], files[1])
    decision = {"rehearsal": a.rehearse, "english": eng, "names": names, **decide(results[0], substances, eng, names)}
    (a.out / "decision.json").write_text(json.dumps(decision, indent=1) + "\n")
    print((a.out / "test.log").read_text(), (a.out / "hard.log").read_text(), json.dumps(decision, indent=1), sep="\n")


if __name__ == "__main__":
    main()
