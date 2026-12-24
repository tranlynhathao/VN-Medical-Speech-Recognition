"""The whole training loop on a very small model of the same kind. Needs the processor of the real model in the cache."""

import copy
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch

tf = pytest.importorskip("transformers")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "jobs"))
import train as job  # noqa: E402

REPO, REVISION = "CohereLabs/cohere-transcribe-2.0-nano", "d99838e261"
ROWS = [("a", 2, "Insulin hạ đường huyết"), ("b", 3, "Bệnh nhân dùng metformin"), ("c", 2, "Siêu âm tim")]


@pytest.fixture(scope="module")
def parts():
    try:
        proc = tf.AutoProcessor.from_pretrained(REPO, revision=REVISION, local_files_only=True)
        config = tf.AutoConfig.from_pretrained(REPO, revision=REVISION, local_files_only=True)
    except OSError:
        pytest.skip("the processor is not in the cache")
    e, d = config.encoder_config, config.decoder_config
    e.num_hidden_layers, e.hidden_size, e.intermediate_size, e.num_attention_heads, e.subsampling_conv_channels = (
        2,
        64,
        128,
        4,
        16,
    )
    (
        d.num_hidden_layers,
        d.hidden_size,
        d.intermediate_size,
        d.num_attention_heads,
        d.num_key_value_heads,
        d.head_dim,
    ) = 1, 64, 128, 4, 2, 16
    d.encoder_hidden_size = 64
    e.num_key_value_heads, e.head_dim = 4, 16
    h = config.alignment_head_config
    h.word_timestamp_layer, h.word_boundary_layer, h.hidden_size = 1, 1, 32
    torch.manual_seed(0)
    return proc, tf.AutoModelForSpeechSeq2Seq.from_config(config, dtype=torch.float32)


@pytest.fixture
def folder(tmp_path):
    rng = np.random.default_rng(0)
    for i, s, _ in ROWS:
        sf.write(tmp_path / f"{i}.flac", rng.normal(0, 0.1, 16000 * s).astype("float32"), 16000)
    return tmp_path


def options(folder, out, *more):
    return job.options(
        [
            "base",
            "t.tsv",
            "v.tsv",
            str(folder),
            str(folder / out),
            "--batch-seconds",
            "6",
            "--lr",
            "3e-3",
            "--encoder-scale",
            "1",
            *more,
        ]
    )


def test_only_the_transcript_and_its_end_are_labelled(parts, folder):
    proc, _ = parts
    x = job.encode(proc, ROWS, folder, "vi")
    for row, (_, _, text) in zip(x["labels"], ROWS, strict=True):
        kept = row[row != -100]
        assert kept[-1] == proc.tokenizer.eos_token_id
        assert proc.tokenizer.decode(kept[:-1]).strip() == text


def test_loss_falls_and_untrained_parts_do_not_move(parts, folder):
    proc, model = parts
    model = copy.deepcopy(model)
    fixed = {k: v.clone() for k, v in model.state_dict().items() if "alignment_head" in k or "running_" in k}
    out = job.train(
        model,
        proc,
        options(folder, "run", "--epochs", "40", "--no-mask", "--accumulate", "1", "--lr", "1e-2"),
        ROWS,
        ROWS,
    )
    losses = [h["valid_loss"] for h in out["history"]]
    assert losses[-1] < 0.3 * losses[0]  # three clips are few enough to learn by heart
    assert fixed and all(torch.equal(v, model.state_dict()[k]) for k, v in fixed.items())
    assert (folder / "run/best/model.safetensors").exists()


def test_a_stopped_run_ends_like_one_that_never_stopped(parts, folder, monkeypatch):
    proc, model = parts
    whole = job.train(copy.deepcopy(model), proc, options(folder, "whole", "--epochs", "3"), ROWS, ROWS)
    real, calls = job.make_batches, []

    def stop(seconds, size, seed, epoch):
        calls.append(epoch)
        if calls.count(2) == 2:  # epoch 2 is about to start: once for the plan, once for the loop
            raise KeyboardInterrupt
        return real(seconds, size, seed, epoch)

    monkeypatch.setattr(job, "make_batches", stop)
    with pytest.raises(KeyboardInterrupt):
        job.train(copy.deepcopy(model), proc, options(folder, "cut", "--epochs", "3"), ROWS, ROWS)
    monkeypatch.setattr(job, "make_batches", real)
    resumed = job.train(copy.deepcopy(model), proc, options(folder, "cut", "--epochs", "3"), ROWS, ROWS)
    a, b = ([h["valid_loss"] for h in r["history"]] for r in (whole, resumed))
    assert a == pytest.approx(b, rel=1e-4)


def test_a_training_that_would_take_too_long_stops_after_its_first_epoch_and_can_go_on(parts, folder):
    proc, model = parts
    with pytest.raises(SystemExit, match="FORECAST"):
        job.train(
            copy.deepcopy(model), proc, options(folder, "slow", "--epochs", "3", "--minutes-left", "0"), ROWS, ROWS
        )
    report = job.train(copy.deepcopy(model), proc, options(folder, "slow", "--epochs", "3"), ROWS, ROWS)
    assert [h["epoch"] for h in report["history"]] == [-1, 0, 1, 2]


def test_a_short_training_can_leave_out_the_state_and_measure_the_masked_loss(parts, folder):
    proc, model = parts
    report = job.train(
        copy.deepcopy(model), proc, options(folder, "short", "--epochs", "1", "--no-state", "--masked-loss"), ROWS, ROWS
    )
    assert not (folder / "short/state.pt").exists() and (folder / "short/best").is_dir()
    assert report["history"][0]["valid_loss_masked"] != report["history"][0]["valid_loss"]
