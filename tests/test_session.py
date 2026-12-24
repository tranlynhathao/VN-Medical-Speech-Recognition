"""The batch size that both trainings share, and one type of GPU for the whole run."""

import importlib.util
import json
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest

FILE = Path(__file__).parents[1] / "jobs/session.py"


@pytest.fixture
def session(tmp_path, monkeypatch):
    monkeypatch.setattr(
        sys, "argv", ["session.py", str(FILE.parents[1]), str(tmp_path / "work"), str(tmp_path / "out")]
    )
    spec = importlib.util.spec_from_file_location("session", FILE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    (tmp_path / "work/meta").mkdir(parents=True)
    (tmp_path / "work/meta/valid_cut.tsv").write_text("a\t3.0\tx\n")
    (tmp_path / "out/logs").mkdir(parents=True)
    return module


def gpu(monkeypatch, fits, error="torch.OutOfMemoryError: CUDA out of memory"):
    """A GPU on which training succeeds only with up to `fits` seconds of audio in a batch."""
    tried = []

    def run(cmd, stdout, **_):
        ok = True
        if "--batch-seconds" in cmd:
            size = cmd[cmd.index("--batch-seconds") + 1]
            ok = int(size) <= fits
            if ok and "--minutes-left" in cmd:  # the cut that the session makes on purpose
                stdout.write("FORECAST: 9 more minutes\n")
                return subprocess.CompletedProcess(cmd, 1)
            tried.append(size)
            folder = Path(cmd[cmd.index("--revision") - 1])
            folder.mkdir(exist_ok=True)
            if ok:
                (folder / "history.json").write_text(json.dumps({"history": [{"gpu_gb": int(tried[-1]) / 10}]}))
        stdout.write("done\n" if ok else error + "\n")
        return subprocess.CompletedProcess(cmd, 0 if ok else 1)

    monkeypatch.setattr(subprocess, "run", run)
    return tried


@pytest.mark.parametrize(
    ("fits", "tried", "chosen"),
    [(160, ["160"], ["160", "2"]), (100, ["160", "80"], ["80", "4"]), (50, ["160", "80", "40"], ["40", "8"])],
)
def test_a_batch_that_does_not_fit_is_halved_and_kept(session, monkeypatch, fits, tried, chosen):
    seen = gpu(monkeypatch, fits)
    session.check_this_gpu(20e9)
    assert seen == tried and json.loads((session.out / "batch.json").read_text()) == chosen and session.failed == []


@pytest.mark.parametrize(
    ("fits", "error", "tried"), [(10, "OutOfMemoryError", ["160", "80", "40"]), (10, "ValueError", ["160"])]
)
def test_it_stops_when_nothing_fits_or_something_else_is_wrong(session, monkeypatch, fits, error, tried):
    seen = gpu(monkeypatch, fits, error)
    with pytest.raises(SystemExit):
        session.check_this_gpu(20e9)
    assert seen == tried and not (session.out / "batch.json").exists()


def test_a_second_gpu_keeps_the_size_of_the_first(session, monkeypatch):
    (session.out / "batch.json").write_text('["80", "4"]')
    seen = gpu(monkeypatch, 160)
    session.check_this_gpu(20e9)
    assert seen == ["80"]


def test_a_batch_that_only_just_fits_is_not_taken(session, monkeypatch):
    seen = gpu(monkeypatch, 160)
    session.check_this_gpu(17e9)  # 16 GB of 17 with the largest batch
    assert seen == ["160", "80"]


def test_a_run_does_not_go_on_with_another_type_of_gpu(session, monkeypatch):
    t4 = {"gpu": "Tesla T4", "memory": 16e9, "training": "float32", "transcribing": "float16"}
    monkeypatch.setattr(session, "this_gpu", lambda: t4)
    assert session.keep_to_one_gpu() == t4 == session.keep_to_one_gpu()
    monkeypatch.setattr(
        session,
        "this_gpu",
        lambda: {**t4, "gpu": "NVIDIA L4", "training": "bfloat16 autocast", "transcribing": "bfloat16"},
    )
    with pytest.raises(SystemExit) as stop:
        session.keep_to_one_gpu()
    assert stop.value.code == 4


def test_blank_or_strange_texts_stop_the_session(tmp_path, monkeypatch):
    import sane

    ids = [f"c{i}" for i in range(20)]
    monkeypatch.setattr(
        sane, "references", lambda _: {i: {"text": "bệnh nhân dùng insulin", "terms": "insulin"} for i in ids}
    )

    def texts(name, make):
        (tmp_path / name).write_text("".join(json.dumps({"id": i, "text": make(k)}) + "\n" for k, i in enumerate(ids)))
        return tmp_path / name

    good, mac = (
        texts("good", lambda k: "bệnh nhân dùng insulin"),
        texts("mac", lambda k: "bệnh nhân dùng insulin" if k else "bệnh nhân"),
    )
    sane.main([str(tmp_path), str(good)])
    for file in (
        texts("blank", lambda k: "" if k < 3 else "bệnh nhân dùng insulin"),
        texts("noise", lambda k: "a a a a a"),
    ):
        with pytest.raises(SystemExit):
            sane.main([str(tmp_path), str(file)])
    with pytest.raises(SystemExit):  # 2 of 80 words apart
        sane.main([str(tmp_path), str(good), "--like", str(mac)])


def test_the_small_file_leaves_out_weights_and_unfinished_trainings(session):
    for name in (
        "gpu.json",
        "runs/valid_untrained.jsonl",
        "runs/valid_full_labels.jsonl",
        "pilot10_full/history.json",
        "pilot10_full/state.pt",
        "pilot10_cut/history.json",
    ):
        (session.out / name).parent.mkdir(parents=True, exist_ok=True)
        (session.out / name).write_text("x")
    session.pack_small()
    session.pack_small()
    with tarfile.open(session.out / "small.tgz") as t:
        assert t.getnames() == [
            "gpu.json",
            "pilot10_full/history.json",
            "runs/valid_full_labels.jsonl",
            "runs/valid_untrained.jsonl",
        ]


def test_only_a_recipe_that_beats_the_untrained_model_on_both_measures_is_chosen(session, tmp_path):
    def result(name, wer, high, terms):
        rows = [
            {"view": "in_recording", "rate": "wer", "points": wer, "low": 2 * wer - high, "high": high},
            {"view": "in_recording", "rate": "terms_right", "points": terms, "high": 9},
        ]
        rows += [{"view": "published", "rate": r, "points": -99, "high": -99} for r in ("wer", "terms_right")]
        (tmp_path / name).write_text(json.dumps({"differences": rows}))
        return tmp_path / name

    clear, better = result("clear", -0.8, -0.2, 1.0), result("better", -1.5, -0.9, 0.4)
    unsure, fewer_terms = result("unsure", -2.0, 0.1, 3.0), result("fewer", -3.0, -2.0, -0.1)
    assert session.best_recipe({"a": clear, "b": better, "c": unsure, "d": fewer_terms}) == "b"
    assert session.best_recipe({"c": unsure, "d": fewer_terms}) is None
    assert [session.verdict(f)[0] for f in (clear, unsure, fewer_terms, result("bad", 14.2, 18.4, -4.9))] == [
        "better",
        "unclear",
        "unclear",
        "damaged",
    ]


@pytest.mark.parametrize("works", [True, False])
def test_the_recipes_session_from_end_to_end_without_a_gpu(session, monkeypatch, works):
    """Three rates, then the other labels with the chosen one, and nothing more when none works."""
    (session.out / "runs").mkdir()
    (session.out / "runs/valid_untrained.jsonl").write_text("{}")
    (session.out / "batch.json").write_text('["80", "4"]')
    monkeypatch.setattr(session, "prepare", dict)
    points, seen = {"1e-5": -1.0, "3e-6": -0.4, "3e-5": 5.0, "full": 0.0}, []

    def run(cmd, stdout, **_):
        if "--lr" in cmd:
            folder = Path(cmd[cmd.index("--revision") - 1])
            (folder / "best").mkdir(parents=True)
            (folder / "best/model").write_text("x")
            (folder / "history.json").write_text("{}")
            seen.append(folder.name)
        elif cmd[1].endswith("transcribe.py"):
            Path(cmd[5]).write_text("{}")
        elif "--json" in cmd:
            rate = Path(cmd[cmd.index("--json") + 1]).name.split("lr")[-1].split("_")[0]
            wer = points.get(rate, 0) if works else 1.0
            Path(cmd[cmd.index("--json") + 1]).write_text(
                json.dumps(
                    {
                        "differences": [
                            {"view": "in_recording", "rate": r, "points": p, "low": p - 0.1, "high": p + 0.1}
                            for r, p in (("wer", wer), ("terms_right", 1.0))
                        ]
                    }
                )
            )
        stdout.write("done\n")
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(subprocess, "run", run)
    assert session.recipes() == 0
    three = ["recipe_cut_lr1e-5", "recipe_cut_lr3e-6", "recipe_cut_lr3e-5"]
    assert seen == ([*three, "recipe_full_lr1e-5"] if works else three)
    with tarfile.open(session.out / "small.tgz") as t:  # the launcher reads the choice from here
        assert "recipe.json" in t.getnames()
    assert sorted(p.name for p in session.out.glob("keep/*")) == (["cut", "full"] if works else [])


def test_the_recipes_session_starts_no_training_that_it_cannot_end(session, monkeypatch):
    (session.out / "runs").mkdir()
    (session.out / "batch.json").write_text('["80", "4"]')
    monkeypatch.setattr(session, "prepare", dict)
    monkeypatch.setattr(session, "HOURS", 0.2)
    monkeypatch.setattr(session, "step", lambda *a, **k: pytest.fail("a step was started"))
    with pytest.raises(SystemExit) as stop:
        session.recipes()
    assert stop.value.code == 3


@pytest.mark.parametrize("hours", [4.0, 0.5])
def test_the_session_on_all_data_from_end_to_end_without_a_gpu(session, monkeypatch, hours):
    (session.out / "runs").mkdir()
    (session.out / "lists").mkdir()
    for name in ("valid_untrained", "valid_2b", *(f"pilot10_{m}" for m in session.MODELS)):
        (session.out / f"runs/{name}.jsonl").write_text(f"{name}\n")
    (session.out / "batch.json").write_text('["80", "4"]')
    monkeypatch.setattr(session, "prepare", dict)
    monkeypatch.setattr(session, "HOURS", hours)
    seen = []

    def run(cmd, stdout, **_):
        job = Path(cmd[1]).name
        seen.append(job)
        if job == "train.py":
            assert cmd[cmd.index("--lr") + 1] == "3e-6" and cmd[3].endswith("all_cut_english.tsv")
            folder = Path(cmd[cmd.index("--revision") - 1])
            (folder / "best").mkdir(parents=True)
            (folder / "best/model").write_text("x")
            (folder / "history.json").write_text("{}")
        elif job == "transcribe.py":
            Path(cmd[5]).write_text("rest\n")
        elif job == "make_lists.py":
            Path(cmd[4] if cmd[2] == "repeat-english" else f"{cmd[5]}/all_cut.tsv").write_text("x\n")
        elif job == "blend.py":
            assert cmd[5] == "0.5"
            Path(cmd[4]).mkdir()
            (Path(cmd[4]) / "config.json").write_text("{}")
        elif "--json" in cmd:
            Path(cmd[cmd.index("--json") + 1]).write_text(
                json.dumps(
                    {
                        "differences": [
                            {"view": "in_recording", "rate": r, "points": p, "low": p - 0.1, "high": p + 0.1}
                            for r, p in (("wer", -1.0), ("terms_right", 1.0))
                        ]
                    }
                )
            )
        stdout.write("done\n")
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(subprocess, "run", run)
    assert session.everything() == (0 if hours == 4 else 3)
    assert (session.work / "all_whisper-turbo.jsonl").read_text() == "pilot10_whisper-turbo\nrest\n"
    labels = ["transcribe.py"] * 4 + ["make_lists.py"] * 2
    assert seen == (
        labels + ["train.py", "blend.py"] + ["transcribe.py", "compare.py", "compare.py", "where.py"] * 2
        if hours == 4
        else labels
    )
    if hours == 4:
        assert (session.out / "keep/all_cut/model").read_text() == "x"
        with tarfile.open(session.out / "small.tgz") as t:  # the launcher fetches the weights when it sees this
            assert {"weights_ready.txt", "history_all_cut.json", "decision.json"} <= set(t.getnames())
        assert json.loads((session.out / "decision.json").read_text())["chosen"] == "all_cut"


def test_the_weights_of_a_training_stopped_early_are_still_kept(session, monkeypatch):
    for folder in ("runs", "lists", "all_cut/best"):
        (session.out / folder).mkdir(parents=True)
    (session.out / "all_cut/best/model").write_text("one epoch")
    (session.out / "batch.json").write_text('["80", "4"]')
    for m in session.MODELS:
        (session.out / f"runs/pilot10_{m}.jsonl").write_text("")
    monkeypatch.setattr(session, "prepare", dict)

    def run(cmd, stdout, **_):
        if Path(cmd[1]).name == "transcribe.py":
            Path(cmd[5]).write_text("")
        stdout.write("FORECAST: 99 more minutes\n")
        return subprocess.CompletedProcess(cmd, int(Path(cmd[1]).name == "train.py"))

    monkeypatch.setattr(subprocess, "run", run)
    with pytest.raises(SystemExit) as stop:
        session.everything()
    assert stop.value.code == 1 and (session.out / "keep/all_cut/model").read_text() == "one epoch"
    with tarfile.open(session.out / "small.tgz") as t:
        assert "weights_ready.txt" in t.getnames()


@pytest.mark.parametrize(
    ("untrained", "larger", "wanted"),
    [
        ((-2.0, -1.0, 8.0), (0.2, 0.9, -1.0), "two more seeds, then test and hard"),
        ((-2.0, -1.0, 8.0), (0.2, 1.4, 3.0), "larger model"),  # too noisy to call level
        ((-2.0, -1.0, 8.0), (-0.5, 0.1, -4.0), "larger model"),  # misses the terms
        ((-1.0, 0.3, 8.0), (-0.5, 0.1, 3.0), "larger model"),  # not better than untrained
    ],
)
def test_the_next_step_follows_the_table_of_the_plan(session, untrained, larger, wanted):
    files = []
    for name, (wer, high, terms) in (("a", untrained), ("b", larger)):
        files.append(session.out / f"{name}.json")
        files[-1].write_text(
            json.dumps(
                {
                    "differences": [
                        {"view": "in_recording", "rate": "wer", "points": wer, "low": wer - 1, "high": high},
                        {
                            "view": "in_recording",
                            "rate": "terms_right",
                            "points": terms,
                            "low": terms - 1,
                            "high": terms + 1,
                        },
                    ]
                }
            )
        )
    assert session.next_step({"x": files[0]}, {"x": files[1]})["next"] == wanted


def test_an_unknown_kind_of_session_is_refused(tmp_path):
    r = subprocess.run(
        [sys.executable, str(FILE), str(FILE.parents[1]), str(tmp_path / "w"), str(tmp_path / "o"), "everythin"],
        capture_output=True,
        text=True,
    )
    assert r.returncode == 1 and "unknown session" in r.stderr


def seen(verdict="better", english=1.0, safe=True, level=True) -> dict:
    return {"verdict": verdict, "english_lost": english, "safe": safe, "level": level}


@pytest.mark.parametrize(
    ("full", "three_quarters", "half", "share", "row"),
    [
        ((seen(english=9), seen(english=10.5)), (seen(), seen()), (seen(), seen()), 1.0, 1),  # English on average
        (
            (seen(english=11), seen(english=5)),
            (seen(), seen()),
            (seen(), seen()),
            0.75,
            1,
        ),  # and with the one that ships
        ((seen(safe=False), seen()), (seen(), seen(safe=False)), (seen(), seen(level=False)), 0.5, 2),
        ((seen(safe=False),), (seen(safe=False),), (seen("unclear"),), None, 3),  # stopped after the shipped seed
        ((seen(), seen("unclear")), (seen("unclear"), seen()), (seen("unclear"), seen()), None, 4),
        ((seen("damaged"),), (seen("unclear"),), (seen("unclear"),), None, 4),
    ],
)
def test_the_share_that_ships_is_safe_keeps_english_and_names_its_row(session, full, three_quarters, half, share, row):
    found = {s: dict(zip(("1", "2"), v, strict=False)) for s, v in ((1.0, full), (0.75, three_quarters), (0.5, half))}
    assert session.share_to_ship(found) == share
    assert session.row_of_the_plan(found)[0] == row


def test_two_seeds_are_trained_mixed_and_judged(session, monkeypatch):
    out, runs, trained, heard, safe = session.out, session.runs, [], [], {"1": True}
    for d in (runs, out / "lists"):
        d.mkdir(parents=True, exist_ok=True)
    for f in (
        runs / "valid_untrained.jsonl",
        runs / "valid_2b.jsonl",
        session.meta / "all_cut_english.tsv",
        session.meta / "valid_cut.tsv",
        session.meta / "repairs.tsv",
    ):
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text("x")
    (out / "batch.json").write_text('["80", "4"]')
    monkeypatch.setattr(session, "prepare", lambda: {})

    def step(name, *cmd, done=None):
        cmd = [str(c) for c in cmd]
        if name.startswith("train_"):
            trained.append(cmd[cmd.index("--seed") + 1])
            folder = Path(cmd[cmd.index("--revision") - 1])
            (folder / "best").mkdir(parents=True)
            (folder / "best/model.safetensors").write_text(f"weights {len(trained)}")
            (folder / "history.json").write_text("{}")
        elif name.startswith("english_"):
            done.write_text(
                json.dumps(
                    {
                        "first": {"all English": 25.0 if "share100" in name else 14.0},
                        "other": {"all English": 12.0},
                    }
                )
            )
        elif name.startswith("substances_"):
            done.write_text(json.dumps({"safe": safe["1"]}))
        elif done and "_against_" in name:
            done.write_text(
                json.dumps(
                    {
                        "differences": [
                            {"rate": r, "view": "in_recording", "low": -3, "high": -1, "points": p}
                            for r, p in (("wer", -2), ("terms_right", 9))
                        ]
                    }
                )
            )
        return True

    def hear(name, model, clips, *more):
        heard.append((name, Path(more[1]).name))
        (runs / f"{name}.jsonl").write_text("x")

    monkeypatch.setattr(session, "step", step)
    monkeypatch.setattr(session, "hear", hear)
    assert session.seeds() == 0
    decision = json.loads((out / "decision_seeds.json").read_text())
    assert trained == ["1", "2"] and (out / "keep/seed1").is_dir() and (out / "weights_ready_seed2.txt").exists()
    assert heard[:3] == [
        ("valid_seed1_share100", "best"),
        ("valid_seed1_share75", "blend_seed1_share75"),
        ("valid_seed1_share50", "blend_seed1_share50"),
    ]
    assert [list(v) for v in decision["found"].values()] == [["1", "2"]] * 3
    assert decision["share"] == 0.75 and decision["row"] == 1
    trained.clear()
    assert session.seeds() == 0 and trained == []  # a second start repeats nothing

    # the machine is lost after two of the three transcripts of seed 2: all of its transcripts belong to new weights
    first = (out / "weights_ready_seed2.txt").read_text()
    (out / "seed2_share50_english.json").write_text("a score of the lost weights")
    session.shutil.rmtree(out / "all_cut_seed2")
    (runs / "valid_seed2_share50.jsonl").unlink()
    heard.clear()
    trained.extend(["-"] * 5)
    assert session.seeds() == 0 and trained[5:] == ["2"] and len(heard) == 3
    assert (out / "weights_ready_seed2.txt").read_text() != first
    assert json.loads((out / "seed2_share50_english.json").read_text())["other"]

    # no share of the seed that would ship is safe: the second training is not paid for
    for p in (*out.glob("seed*"), *out.glob("all_cut_seed*"), *runs.glob("valid_seed*")):
        session.shutil.rmtree(p) if p.is_dir() else p.unlink()
    trained.clear()
    safe["1"] = False
    assert session.seeds() == 0 and trained == ["1"]
    decision = json.loads((out / "decision_seeds.json").read_text())
    assert decision["share"] is None and decision["row"] == 3 and decision["seeds"] == 1
