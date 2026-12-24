"""One GPU session: everything that decides how the full training is done.

Usage: python session.py CODE_DIR WORK_DIR OUT_DIR [recipes | everything | seeds]
WORK_DIR/meta is staged beforehand; the recordings are fetched here from the public dataset. Every step leaves its result in
OUT_DIR and is skipped when it is already there, so the session can stop and start again. Test and hard clips are only
transcribed by untrained models, to fix which words are absent; nothing here prints a score on them.

"recipes" is the shorter session that looks for a learning rate which does not damage the model; it goes on from the texts of the
untrained model and the labels that an earlier session left in OUT_DIR.

"everything" cleans the labels of the whole training set, trains on it at the rate that the search found, and compares the result
and its half-way blend with the untrained model. It needs the texts that the first session left in OUT_DIR.

"seeds" trains twice, with two other seeds, on the labels whose substance names were corrected (WORK_DIR/meta/all_cut_english.tsv),
and picks how much of the training to mix into the untrained weights, so that clips spoken wholly in English do not suffer. It
needs the texts of the untrained models that the first session left in OUT_DIR.

A run stays on one type of GPU: every comparison is between texts from the same one. SESSION_HOURS (6) is what the session may
take; it stops after the first epoch of a training when the forecast is longer.
"""

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

code, work, out = (Path(x).resolve() for x in sys.argv[1:4])
meta, runs, py = work / "meta", out / "runs", sys.executable
env = {
    **os.environ,
    "PYTHONPATH": f"{code / 'src'}:{code / 'scripts'}",
    "PYTHONUNBUFFERED": "1",
    "TOKENIZERS_PARALLELISM": "false",
}
MODELS = ("cohere-nano", "qwen3-asr-0.6b", "chunkformer", "whisper-turbo")
BASE, REVISION = "CohereLabs/cohere-transcribe-2.0-nano", "d99838e261"
failed = []
began, HOURS = time.time(), float(os.environ.get("SESSION_HOURS", "6"))


def pack_small() -> None:
    """Everything but the weights in one small file, to be copied off the machine while the session runs. A training whose
    transcripts are not there yet is left out: without its weights it has to be done again."""
    keep = [
        p
        for p in (*out.glob("*.*"), *out.glob("lists/*"), *out.glob("logs/*"), *runs.glob("*.jsonl"))
        if p.is_file() and p.name[:6] != "small."
    ]
    keep += [
        p for p in out.glob("pilot10_*/history.json") if (runs / f"valid_{p.parent.name[8:]}_labels.jsonl").exists()
    ]
    with tarfile.open(out / "small.part", "w:gz") as t:
        for p in sorted(keep):
            t.add(p, p.relative_to(out))
    (out / "small.part").replace(out / "small.tgz")


def step(name: str, *cmd, done: Path | None = None) -> bool:
    if done is not None and done.exists():
        return True
    start = time.time()
    with open(out / "logs" / f"{name}.log", "a") as log:
        ok = subprocess.run([str(c) for c in cmd], env=env, stdout=log, stderr=subprocess.STDOUT).returncode == 0
    last = (out / "logs" / f"{name}.log").read_text(errors="replace").strip().splitlines()[-1:]
    print(
        json.dumps(
            {"step": name, "ok": ok, "seconds": round(time.time() - start), "last": last[0][:300] if last else ""},
            ensure_ascii=False,
        ),
        flush=True,
    )
    if not ok:
        failed.append(name)
    pack_small()
    return ok


def hear(name: str, model: str, clips: str, *more) -> Path:
    """Transcribe into a .part file that gets its final name only when the list is complete."""
    final, part = runs / f"{name}.jsonl", runs / f"{name}.part"
    if (
        step(
            name,
            py,
            code / "jobs/transcribe.py",
            model,
            meta / clips,
            work / "flac",
            part,
            "--batch",
            "32",
            *more,
            done=final,
        )
        and part.exists()
    ):
        part.rename(final)
    return final


def stop_on_failure() -> None:
    if failed:
        print(json.dumps({"failed": failed}), flush=True)
        sys.exit(1)


def compare(name: str, new: Path, old: Path, by: str = "video") -> None:
    """Differences are always `new` minus `old`, the direction the decision rules are written in."""
    step(
        name,
        py,
        code / "scripts/compare.py",
        "score",
        work,
        "valid",
        meta / "absent_valid.tsv",
        new,
        old,
        "--by",
        by,
        "--json",
        out / f"{name}.json",
        done=out / f"{name}.json",
    )


def tail(name: str) -> str:
    return (out / "logs" / f"{name}.log").read_text(errors="replace")[-4000:]


def minutes_left() -> float:
    return HOURS * 60 - (time.time() - began) / 60


def this_gpu() -> dict:
    ask = "import json, torch; p = torch.cuda.get_device_properties(0); print(json.dumps([p.name, p.total_memory, torch.cuda.is_bf16_supported(including_emulation=False)]))"
    name, memory, bf16 = json.loads(
        subprocess.run([py, "-c", ask], env=env, capture_output=True, text=True, check=True).stdout.splitlines()[-1]
    )
    return {
        "gpu": name,
        "memory": memory,
        "training": "bfloat16 autocast" if bf16 else "float32",
        "transcribing": "bfloat16" if bf16 else "float16",
    }


def keep_to_one_gpu() -> dict:
    now, first = this_gpu(), out / "gpu.json"
    if not first.exists():
        first.write_text(json.dumps(now))
    before = json.loads(first.read_text())
    if any(now[k] != before[k] for k in ("gpu", "training", "transcribing")):
        print(
            json.dumps({"refused": "another type of GPU than the results in OUT_DIR", "before": before, "now": now}),
            flush=True,
        )
        sys.exit(4)
    return now


def check_this_gpu(memory: int) -> None:
    """The heaviest batch of every model, one training pass at the full batch size, reload and decode. Lives outside OUT_DIR: a new GPU is checked again."""
    here = work / "trial"
    here.mkdir(exist_ok=True)
    longest = sorted(
        (meta / "valid_cut.tsv").read_text(encoding="utf-8").splitlines(True), key=lambda x: -float(x.split("\t")[1])
    )
    (here / "64.tsv").write_text("".join(longest[:64]), encoding="utf-8")
    (here / "32.tsv").write_text("".join(longest[:32]), encoding="utf-8")
    step(
        "trial_imports",
        py,
        "-c",
        "import chunkformer, jiwer, transformers; from torchaudio.functional import forced_align; print('ok')",
    )
    for m in (*MODELS, "cohere-2b"):
        step(
            f"trial_{m}",
            py,
            code / "jobs/transcribe.py",
            m,
            here / "32.tsv",
            work / "flac",
            here / f"{m}.jsonl",
            "--batch",
            "32",
            done=here / f"{m}.jsonl",
        )
        stop_on_failure()
    # The two trainings have to use the same batches, so the size is settled here once. The second choice puts as much audio in every step.
    if not (here / "model/history.json").exists():
        settled = out / "batch.json"  # an earlier GPU of this run has settled it: this one has to manage the same
        sizes = [json.loads(settled.read_text())] if settled.exists() else [["160", "2"], ["80", "4"], ["40", "8"]]
        for size in sizes:
            shutil.rmtree(here / "model", ignore_errors=True)
            train = (
                "trial_train",
                py,
                code / "jobs/train.py",
                BASE,
                here / "64.tsv",
                here / "32.tsv",
                work / "flac",
                here / "model",
                "--revision",
                REVISION,
                "--epochs",
                "2",
                "--batch-seconds",
                size[0],
                "--accumulate",
                size[1],
            )
            # Cut after the first epoch on purpose, then go on from what was saved.
            if not step(*train, "--minutes-left", "0") and "FORECAST" in tail("trial_train"):
                failed.remove("trial_train")
                step(*train)
            if "trial_train" not in failed:
                peak = json.loads((here / "model/history.json").read_text())["history"][-1]["gpu_gb"] * 1e9 / memory
                if peak <= 0.9 or size == sizes[-1]:  # a long training needs some room
                    settled.write_text(json.dumps(size))
                    break
                continue
            if "OutOfMemoryError" not in tail("trial_train"):
                break
            if size != sizes[-1]:
                failed.remove("trial_train")
    stop_on_failure()
    step(
        "trial_reload",
        py,
        code / "jobs/transcribe.py",
        "cohere-nano",
        here / "32.tsv",
        work / "flac",
        here / "reload.jsonl",
        "--batch",
        "32",
        "--weights",
        here / "model/best",
        done=here / "reload.jsonl",
    )
    stop_on_failure()


def sane(name: str, *files, like: Path | None = None) -> None:
    step(name, py, code / "scripts/sane.py", work, *files, *(("--like", like) if like else ()))
    stop_on_failure()


def prepare() -> dict:
    for d in (runs, out / "logs", out / "lists", work / "parquet"):
        d.mkdir(parents=True, exist_ok=True)
    step(
        "install",
        py,
        "-m",
        "pip",
        "install",
        "-q",
        "transformers==5.27.1",
        "accelerate==1.16.0",
        "jiwer==4.0.0",
        "soundfile",
        "soxr",
        "librosa",
        "sentencepiece",
        "colorama",
        "pydub",
        "textgrid",
        "langid",
        "tensorboardX",
    )
    step("install_chunkformer", py, "-m", "pip", "install", "-q", "--no-deps", "chunkformer==1.2.2")
    stop_on_failure()
    step("audio", py, code / "scripts/prepare_audio.py", work)
    stop_on_failure()
    return keep_to_one_gpu()


def verdict(file: Path) -> tuple[str, float]:
    """better: the interval of the word error rate is below zero and more terms are right; damaged: the interval is above zero;
    unclear: everything else. Also the difference in word error rate. Fixed before any recipe was trained."""
    d = {x["rate"]: x for x in json.loads(file.read_text())["differences"] if x["view"] == "in_recording"}
    better = d["wer"]["high"] < 0 and d["terms_right"]["points"] > 0
    return "better" if better else "damaged" if d["wer"]["low"] > 0 else "unclear", d["wer"]["points"]


def best_recipe(files: dict[str, Path]) -> str | None:
    """The lowest word error rate among the recipes that are better than the untrained model."""
    good = {name: points for name, (kind, points) in ((n, verdict(f)) for n, f in files.items()) if kind == "better"}
    return min(good, key=good.get) if good else None


def recipes() -> int:
    prepare()
    base, size = runs / "valid_untrained.jsonl", json.loads((out / "batch.json").read_text())

    def arm(labels: str, rate: str, *more) -> tuple[Path, Path]:
        if minutes_left() < 20:
            print(
                json.dumps(
                    {
                        "stopped": f"{minutes_left():.0f} minutes left, a training needs about 15",
                        "not done": f"{labels} {rate}",
                    }
                ),
                flush=True,
            )
            sys.exit(3)
        name = f"{labels}_lr{rate}"
        folder = out / f"recipe_{name}"
        step(
            f"train_{name}",
            py,
            code / "jobs/train.py",
            BASE,
            out / f"lists/pilot10_{labels}.tsv",
            meta / "valid_cut.tsv",
            work / "flac",
            folder,
            "--revision",
            REVISION,
            "--epochs",
            "3",
            "--batch-seconds",
            size[0],
            "--accumulate",
            size[1],
            "--lr",
            rate,
            "--no-state",
            *more,
            done=folder / "history.json",
        )
        stop_on_failure()
        shutil.copy(folder / "history.json", out / f"history_{name}.json")
        text = hear(f"valid_{name}", "cohere-nano", "valid.tsv", "--weights", folder / "best")
        compare(f"{name}_against_untrained", text, base)
        stop_on_failure()
        return text, out / f"{name}_against_untrained.json"

    tried = {
        rate: arm("cut", rate, *(["--masked-loss"] if rate == "1e-5" else [])) for rate in ("1e-5", "3e-6", "3e-5")
    }
    chosen = best_recipe({rate: file for rate, (_, file) in tried.items()})
    (out / "recipe.json").write_text(
        json.dumps({"chosen": chosen, "verdicts": {rate: verdict(file) for rate, (_, file) in tried.items()}})
    )
    pack_small()
    print(json.dumps({"chosen": chosen}), flush=True)
    if chosen:  # the question of the first session again, now with a recipe that works
        full, _ = arm("full", chosen)
        compare("recipe_cut_against_full_labels", tried[chosen][0], full)
        for labels in ("cut", "full"):
            shutil.copytree(out / f"recipe_{labels}_lr{chosen}/best", out / f"keep/{labels}", dirs_exist_ok=True)
    print(json.dumps({"failed": failed}), flush=True)
    return len(failed)


RATE, ENGLISH, SHARE = "3e-6", 4, 0.5  # fixed in the plan before the training
WORSE_WER, WORSE_TERMS = 1.0, -2.0  # points: how far behind the larger model still counts as level with it


def next_step(against_untrained: dict[str, Path], against_larger: dict[str, Path]) -> dict:
    """The row of the plan's table that the results fall in, written down before anyone reads them."""
    verdicts = {name: verdict(f) for name, f in against_untrained.items()}
    chosen = best_recipe(against_untrained)
    if chosen is None:
        return {"chosen": None, "verdicts": verdicts, "next": "larger model"}
    d = {
        x["rate"]: x
        for x in json.loads(against_larger[chosen].read_text())["differences"]
        if x["view"] == "in_recording"
    }
    level = d["wer"]["high"] <= WORSE_WER and d["terms_right"]["points"] >= WORSE_TERMS
    return {
        "chosen": chosen,
        "verdicts": verdicts,
        "level_with_larger": level,
        "next": "two more seeds, then test and hard" if level else "larger model",
    }


def everything() -> int:
    prepare()
    base, larger, size = (
        runs / "valid_untrained.jsonl",
        runs / "valid_2b.jsonl",
        json.loads((out / "batch.json").read_text()),
    )
    whole = []
    for m in MODELS:
        rest, both = hear(f"rest_{m}", m, "train_rest.tsv"), work / f"all_{m}.jsonl"
        stop_on_failure()
        both.write_text(
            (runs / f"pilot10_{m}.jsonl").read_text(encoding="utf-8") + rest.read_text(encoding="utf-8"),
            encoding="utf-8",
        )
        whole.append(both)
    lists = [py, code / "scripts/make_lists.py"]
    step(
        "labels_all",
        *lists,
        "labels",
        work,
        meta / "train_nonempty.tsv",
        out / "lists",
        "all",
        "--absent-from",
        *whole,
        done=out / "lists/all_cut.tsv",
    )
    stop_on_failure()
    step(
        "repeat_english",
        *lists,
        "repeat-english",
        out / "lists/all_cut.tsv",
        out / "lists/all_cut_english.tsv",
        str(ENGLISH),
        done=out / "lists/all_cut_english.tsv",
    )
    stop_on_failure()
    if minutes_left() < 115:  # three epochs of up to 29 minutes, saving and scoring
        print(json.dumps({"stopped": f"{minutes_left():.0f} minutes left for the training"}), flush=True)
        return 3
    folder = out / "all_cut"
    step(
        "train_all_cut",
        py,
        code / "jobs/train.py",
        BASE,
        out / "lists/all_cut_english.tsv",
        meta / "valid_cut.tsv",
        work / "flac",
        folder,
        "--revision",
        REVISION,
        "--epochs",
        "3",
        "--batch-seconds",
        size[0],
        "--accumulate",
        size[1],
        "--lr",
        RATE,
        "--minutes-left",
        f"{max(0, minutes_left() - 20):.0f}",
        done=folder / "history.json",
    )
    if (folder / "best").exists():  # also when it was stopped after an epoch
        shutil.copytree(folder / "best", out / "keep/all_cut", dirs_exist_ok=True)
        (out / "weights_ready.txt").write_text("keep/all_cut\n")
        pack_small()
    stop_on_failure()
    shutil.copy(folder / "history.json", out / "history_all_cut.json")
    step(
        "blend",
        py,
        code / "jobs/blend.py",
        BASE,
        folder / "best",
        work / "blend",
        str(SHARE),
        "--revision",
        REVISION,
        done=work / "blend/config.json",
    )
    stop_on_failure()
    for name, weights in (("all_cut", folder / "best"), ("all_cut_blend", work / "blend")):
        text = hear(f"valid_{name}", "cohere-nano", "valid.tsv", "--weights", weights)
        stop_on_failure()
        compare(f"{name}_against_untrained", text, base)
        compare(f"{name}_against_2b", text, larger)
        step(f"where_{name}", py, code / "scripts/where.py", work, "valid", meta / "absent_valid.tsv", text, base)
        stop_on_failure()
    both = ("all_cut", "all_cut_blend")
    decision = next_step(
        {n: out / f"{n}_against_untrained.json" for n in both}, {n: out / f"{n}_against_2b.json" for n in both}
    )
    (out / "decision.json").write_text(json.dumps(decision, indent=1))
    pack_small()
    print(json.dumps(decision), flush=True)
    return len(failed)


# Fixed in the plan for two more seeds: seed 0 had been looked at, so the model of the demo is that of seed 1, whatever comes out.
SEEDS, SHIPPED, SHARES, ENGLISH_LOSS = ("1", "2"), "1", (1.0, 0.75, 0.5), 10.0
Found = dict[float, dict[str, dict]]  # share: seed: verdict, english_lost, safe, level (see judge_seed)


def share_to_ship(found: Found) -> float | None:
    """The largest share of the training that is better than the untrained model with every seed, is safe with every seed (it
    neither writes one substance for another nor loses names, scripts/substances.py), and loses at most ENGLISH_LOSS points of
    word error rate on the clips spoken wholly in English, both on average and with the seed that is shipped."""
    for share in sorted(found, reverse=True):
        rows = found[share].values()
        if (
            all(r["verdict"] == "better" and r["safe"] for r in rows)
            and sum(r["english_lost"] for r in rows) / len(rows) <= ENGLISH_LOSS
            and found[share][SHIPPED]["english_lost"] <= ENGLISH_LOSS
        ):
            return share
    return None


def row_of_the_plan(found: Found) -> tuple[int, str]:
    """The first row of the plan's table that fits."""
    share = share_to_ship(found)
    if share:
        return (
            (1, "test and hard, once")
            if all(r["level"] for r in found[share].values())
            else (2, "test and hard, once, and no claim to be level with the larger model")
        )
    if any(all(r["verdict"] == "better" for r in seeds.values()) for seeds in found.values()):
        return 3, "no demo: substances are confused, names are lost or English is lost"
    return 4, "stop: the gain does not repeat with every seed"


def judge_seed(name: str, base: Path, larger: Path) -> dict:
    """Everything the plan asks of one set of weights, on validation."""
    text = runs / f"valid_{name}.jsonl"
    compare(f"{name}_against_untrained", text, base)
    compare(f"{name}_against_2b", text, larger)
    rates, names = out / f"{name}_english.json", out / f"{name}_substances.json"
    given = (work, "valid", meta / "absent_valid.tsv", text, base)
    step(f"english_{name}", py, code / "scripts/where.py", *given, rates, done=rates)
    step(f"substances_{name}", py, code / "scripts/substances.py", *given, "--json", names, done=names)
    stop_on_failure()
    r, against = json.loads(rates.read_text()), {n: out / f"{name}_against_{n}.json" for n in ("untrained", "2b")}
    return {
        "verdict": verdict(against["untrained"])[0],
        "english_lost": r["first"]["all English"] - r["other"]["all English"],
        "safe": json.loads(names.read_text())["safe"],
        "level": next_step({name: against["untrained"]}, {name: against["2b"]}).get("level_with_larger", False),
    }


def seeds() -> int:
    base, larger, labels, watched = (
        runs / "valid_untrained.jsonl",
        runs / "valid_2b.jsonl",
        meta / "all_cut_english.tsv",
        meta / "valid_cut.tsv",
    )
    prepare()
    size = json.loads((out / "batch.json").read_text())
    if missing := [f for f in (base, larger, labels, watched, meta / "repairs.tsv") if not f.exists()]:
        raise SystemExit(f"not here: {missing}")
    step("labels_are_corrected", py, code / "scripts/make_lists.py", "check", work, labels, watched)
    stop_on_failure()

    found = {s: {} for s in SHARES}
    for at, k in enumerate(SEEDS):
        mine, folder = {s: f"seed{k}_share{round(100 * s)}" for s in SHARES}, out / f"all_cut_seed{k}"
        if not all((runs / f"valid_{n}.jsonl").exists() for n in mine.values()):
            if minutes_left() < 85:  # three epochs of 21 minutes, saving and scoring
                print(json.dumps({"stopped": f"{minutes_left():.0f} minutes left for seed {k}"}), flush=True)
                return 3
            if not (folder / "history.json").exists():
                # trained again on a new machine: no transcript or score of the lost weights may stay
                for n in mine.values():
                    for old in (runs / f"valid_{n}.jsonl", *out.glob(f"{n}_*.json")):
                        old.unlink(missing_ok=True)
            step(
                f"train_seed{k}",
                py,
                code / "jobs/train.py",
                BASE,
                labels,
                watched,
                work / "flac",
                folder,
                "--revision",
                REVISION,
                "--epochs",
                "3",
                "--batch-seconds",
                size[0],
                "--accumulate",
                size[1],
                "--lr",
                RATE,
                "--seed",
                k,
                "--minutes-left",
                f"{max(0, minutes_left() / (len(SEEDS) - at) - 15):.0f}",
                done=folder / "history.json",
            )
            stop_on_failure()  # also a training that was cut short: half a training answers nothing here
            shutil.copy(folder / "history.json", out / f"history_seed{k}.json")
            shutil.copytree(folder / "best", out / f"keep/seed{k}", dirs_exist_ok=True)
            with open(folder / "best/model.safetensors", "rb") as f:
                # tells the copies at home which training they belong to
                mark = hashlib.file_digest(f, "sha256").hexdigest()[:16]
            (out / f"weights_ready_seed{k}.txt").write_text(mark + "\n")
            pack_small()
            for s, name in mine.items():
                weights = folder / "best" if s == 1 else work / f"blend_{name}"
                if s != 1:
                    step(
                        f"blend_{name}",
                        py,
                        code / "jobs/blend.py",
                        BASE,
                        folder / "best",
                        weights,
                        str(s),
                        "--revision",
                        REVISION,
                        done=weights / "config.json",
                    )
                    stop_on_failure()
                hear(f"valid_{name}", "cohere-nano", "valid.tsv", "--weights", weights)
                stop_on_failure()
        for s, name in mine.items():
            found[s][k] = judge_seed(name, base, larger)
        if share_to_ship(found) is None:  # the shipped seed comes first: another seed cannot save it
            break

    row, then = row_of_the_plan(found)
    decision = {"share": share_to_ship(found), "row": row, "next": then, "seeds": len(found[1.0]), "found": found}
    (out / "decision_seeds.json").write_text(json.dumps(decision, indent=1))
    pack_small()
    print(json.dumps(decision), flush=True)
    return len(failed)


def main() -> int:
    check_this_gpu(prepare()["memory"])
    sane("trial_texts", *(work / f"trial/{m}.jsonl" for m in (*MODELS, "cohere-2b", "reload")))

    # what decides the labels
    pilot = [hear(f"pilot10_{m}", m, "pilot10.tsv") for m in MODELS]
    stop_on_failure()
    step(
        "labels",
        py,
        code / "scripts/make_lists.py",
        "labels",
        work,
        meta / "pilot10.tsv",
        out / "lists",
        "pilot10",
        "--absent-from",
        *pilot,
        done=out / "lists/pilot10_cut.tsv",
    )
    stop_on_failure()

    # two ideas that need no training, against the same model on the same GPU
    base = hear("valid_untrained", "cohere-nano", "valid.tsv")
    stop_on_failure()
    sane("untrained_like_elsewhere", base, like=meta / "valid_cohere-nano.jsonl")
    for name, model, more in (("auto_language", "cohere-nano", ("--language", "auto")), ("2b", "cohere-2b", ())):
        text = hear(f"valid_{name}", model, "valid.tsv", *more)
        stop_on_failure()
        compare(f"{name}_against_untrained", text, base)

    # the same training twice; only the labels differ
    size = json.loads((out / "batch.json").read_text())
    arms = {}
    for arm, share in (
        ("full", 4 / 10),
        ("cut", 4 / 5),
    ):  # the 4 epochs after the first, of the 10 and then the 5 still to come
        folder = out / f"pilot10_{arm}"
        step(
            f"train_{arm}",
            py,
            code / "jobs/train.py",
            BASE,
            out / f"lists/pilot10_{arm}.tsv",
            meta / "valid_cut.tsv",
            work / "flac",
            folder,
            "--revision",
            REVISION,
            "--epochs",
            "5",
            "--batch-seconds",
            size[0],
            "--accumulate",
            size[1],
            "--minutes-left",
            f"{max(0, minutes_left() - 30) * share:.0f}",
            done=folder / "history.json",
        )
        stop_on_failure()
        arms[arm] = hear(f"valid_{arm}_labels", "cohere-nano", "valid.tsv", "--weights", folder / "best")
        stop_on_failure()
        compare(f"{arm}_labels_against_untrained", arms[arm], base)
        stop_on_failure()
    compare("cut_against_full_labels", arms["cut"], arms["full"])
    compare("cut_against_full_labels_by_channel", arms["cut"], arms["full"], by="group")

    # which words of the test and hard clips are absent; no score is computed
    if minutes_left() < 45:
        print(
            json.dumps({"left out": "test and hard, no time; the pilot does not need them", "failed": failed}),
            flush=True,
        )
        return len(failed)
    held = [meta / "test_hard_cohere-nano.jsonl", *(hear(f"test_hard_{m}", m, "test_hard.tsv") for m in MODELS[1:])]
    stop_on_failure()
    for split in ("test", "hard"):
        step(
            f"freeze_{split}",
            py,
            code / "scripts/compare.py",
            "freeze",
            work,
            split,
            out / f"absent_{split}.tsv",
            "--absent-from",
            *held,
            done=out / f"absent_{split}.tsv",
        )
    print(json.dumps({"failed": failed}), flush=True)
    return len(failed)


if __name__ == "__main__":
    kinds = {"": main, "recipes": recipes, "everything": everything, "seeds": seeds}
    if " ".join(sys.argv[4:]) not in kinds:
        raise SystemExit(f"unknown session: {sys.argv[4:]}")
    sys.exit(kinds[" ".join(sys.argv[4:])]())
