"""Fine-tune Cohere Transcribe 2 on a list of recordings.

Usage: python train.py BASE TRAIN.tsv VALID.tsv AUDIO_DIR OUT_DIR [options]
TRAIN.tsv and VALID.tsv have three columns: id, seconds, text. The recording of an id is AUDIO_DIR/<id>.flac at 16 kHz.

The run writes OUT_DIR/state.pt after every epoch and continues from it when started again with the same options.
OUT_DIR/best holds the weights with the lowest validation loss. Test sets are never read here.
"""

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import soundfile as sf
import torch

from medasr.batches import make_batches, mask_features, rate_factor


def read_list(path: Path, limit: int | None = None) -> list[tuple[str, float, str]]:
    rows = [x.split("\t") for x in path.read_text(encoding="utf-8").splitlines()][:limit]
    return [(i, float(s), t) for i, s, t in rows]


def encode(proc, rows, audio: Path, language: str | None):
    """Model inputs with labels; only the transcript and its end token are labelled."""
    talks = [
        [
            {
                "role": "user",
                "content": [
                    {"type": "audio", "audio": sf.read(audio / f"{i}.flac", dtype="float32")[0]},
                    {"type": "text", "language": language, "transcript_mode": "verbatim"},
                ],
            },
            {"role": "assistant", "content": text},
        ]
        for i, _, text in rows
    ]
    return proc.apply_chat_template(talks, tokenize=True, return_dict=True, processor_kwargs={"output_labels": True})


def set_modes(model) -> None:
    """Train mode, except that batch normalisation keeps the statistics learned from the original large batches."""
    model.train()
    for m in model.modules():
        if isinstance(m, torch.nn.BatchNorm1d):
            m.eval()


def parameter_groups(model, lr: float, encoder_scale: float, decay: float) -> list[dict]:
    """The encoder learns more slowly than the decoder; the word-time heads get no loss and stay as they are."""
    for p in model.alignment_head.parameters():
        p.requires_grad_(False)
    groups = {}
    for name, p in model.named_parameters():
        if p.requires_grad:
            key = (lr * (encoder_scale if ".encoder." in name else 1.0), decay if p.ndim > 1 else 0.0)
            groups.setdefault(key, []).append(p)
    return [{"params": v, "lr": a, "base": a, "weight_decay": b} for (a, b), v in groups.items()]


@torch.inference_mode()
def validation_loss(model, proc, rows, audio, language, batch_seconds, cast, mask=None) -> float:
    model.eval()
    total = count = 0
    for b in make_batches([r[1] for r in rows], batch_seconds, 0, 0):
        x = encode(proc, [rows[i] for i in b], audio, language).to(model.device)
        if mask is not None:
            x["input_features"] = mask_features(x["input_features"], x["attention_mask"].sum(1), mask)
        n = int((x["labels"] != -100).sum())
        with cast():
            total += float(model(**x).loss) * n
        count += n
    return total / count


def train(model, proc, args, train_rows, valid_rows) -> dict:
    device = model.device
    half = torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported(including_emulation=False) else None
    cast = lambda: torch.autocast(device.type, half or torch.float32, enabled=half is not None)  # noqa: E731
    seconds = [r[1] for r in train_rows]
    steps = [
        math.ceil(len(make_batches(seconds, args.batch_seconds, args.seed, e)) / args.accumulate)
        for e in range(args.epochs)
    ]
    total, warmup = sum(steps), max(1, round(sum(steps) * args.warmup))
    opt = torch.optim.AdamW(parameter_groups(model, args.lr, args.encoder_scale, args.decay), betas=(0.9, 0.98))
    history, best, first, step, began = [], math.inf, 0, 0, time.time()
    settings = {k: str(v) for k, v in vars(args).items() if k not in ("out", "minutes_left", "state", "masked_loss")}
    settings["rows"] = hashlib.sha256(json.dumps([train_rows, valid_rows]).encode()).hexdigest()
    state = args.out / "state.pt"
    args.out.mkdir(parents=True, exist_ok=True)
    if state.exists():
        old = torch.load(state, map_location="cpu", weights_only=True)
        if old["settings"] != settings:
            raise SystemExit(f"{state} belongs to a run with other options")
        model.load_state_dict(old["model"])
        opt.load_state_dict(old["optimizer"])
        history, best, first, step = old["history"], old["best"], old["epoch"] + 1, old["step"]
    else:
        history.append(
            {
                "epoch": -1,
                "valid_loss": validation_loss(
                    model, proc, valid_rows, args.audio, args.language, args.batch_seconds, cast
                ),
            }
        )
        if args.masked_loss:  # how much harder the masked recordings are for the model as it came
            history[-1]["valid_loss_masked"] = validation_loss(
                model,
                proc,
                valid_rows,
                args.audio,
                args.language,
                args.batch_seconds,
                cast,
                torch.Generator().manual_seed(0),
            )
        print(json.dumps(history[-1]), flush=True)

    for epoch in range(first, args.epochs):
        set_modes(model)
        torch.manual_seed(args.seed * 1000 + epoch)  # a run that was cut goes on with the same dropout
        batches, start, seen, summed = make_batches(seconds, args.batch_seconds, args.seed, epoch), time.time(), 0, 0.0
        rng = torch.Generator().manual_seed(args.seed * 1000 + epoch)
        for at in range(0, len(batches), args.accumulate):
            part = [
                encode(proc, [train_rows[i] for i in b], args.audio, args.language)
                for b in batches[at : at + args.accumulate]
            ]
            tokens = sum(int((x["labels"] != -100).sum()) for x in part)
            for x in part:
                if args.mask:
                    x["input_features"] = mask_features(x["input_features"], x["attention_mask"].sum(1), rng)
                n = int((x["labels"] != -100).sum())
                with cast():
                    loss = model(**x.to(device)).loss * n / tokens
                loss.backward()
                summed += float(loss.detach()) * tokens
            seen += tokens
            norm = torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g["params"]], 1.0)
            if not torch.isfinite(norm):
                raise SystemExit(f"the gradient is not finite at step {step}")
            for g in opt.param_groups:
                g["lr"] = g["base"] * rate_factor(step, total, warmup)
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1
        valid = validation_loss(model, proc, valid_rows, args.audio, args.language, args.batch_seconds, cast)
        history.append(
            {
                "epoch": epoch,
                "step": step,
                "train_loss": summed / seen,
                "valid_loss": valid,
                "seconds": round(time.time() - start, 1),
                "gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if device.type == "cuda" else None,
            }
        )
        print(json.dumps(history[-1]), flush=True)
        if valid < best:
            best = valid
            model.save_pretrained(args.out / "best")
            proc.save_pretrained(args.out / "best")
        if args.state:
            torch.save(
                {
                    "model": model.state_dict(),
                    "optimizer": opt.state_dict(),
                    "history": history,
                    "best": best,
                    "epoch": epoch,
                    "step": step,
                    "settings": settings,
                },
                args.out / "state.tmp",
            )
            (args.out / "state.tmp").replace(state)
        minutes = (time.time() - start) / 60 * (args.epochs - 1 - epoch)
        left = None if args.minutes_left is None else args.minutes_left - (time.time() - began) / 60
        if epoch == first and left is not None and minutes > max(0, left):
            raise SystemExit(f"FORECAST: {minutes:.0f} more minutes, {left:.0f} left; stopped after epoch {epoch}")
    report = {"settings": settings, "steps": total, "history": history}
    (args.out / "history.json").write_text(json.dumps(report, indent=1) + "\n")
    return report


def options(argv=None) -> argparse.Namespace:
    a = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    a.add_argument("base")
    a.add_argument("train", type=Path)
    a.add_argument("valid", type=Path)
    a.add_argument("audio", type=Path)
    a.add_argument("out", type=Path)
    a.add_argument("--revision")
    a.add_argument(
        "--language",
        default="vi",
        type=lambda s: None if s == "auto" else s,
        help="'auto': the model finds the language",
    )
    a.add_argument("--epochs", type=int, default=5)
    a.add_argument("--batch-seconds", type=float, default=160)
    a.add_argument("--accumulate", type=int, default=2)
    a.add_argument("--lr", type=float, default=1e-4)
    a.add_argument("--encoder-scale", type=float, default=0.3)
    a.add_argument("--decay", type=float, default=0.01)
    a.add_argument("--warmup", type=float, default=0.1, help="share of all steps")
    a.add_argument("--mask", action=argparse.BooleanOptionalAction, default=True)
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--limit", type=int, help="first N training rows, for a trial")
    a.add_argument(
        "--state", action=argparse.BooleanOptionalAction, default=True, help="save what is needed to go on after a cut"
    )
    a.add_argument(
        "--masked-loss", action="store_true", help="also measure the first validation loss on masked recordings"
    )
    a.add_argument("--minutes-left", type=float, help="stop after the first epoch when the others would take longer")
    return a.parse_args(argv)


def main() -> None:
    import transformers as tf

    args = options()
    torch.manual_seed(args.seed)
    proc = tf.AutoProcessor.from_pretrained(args.base, revision=args.revision)
    model = tf.AutoModelForSpeechSeq2Seq.from_pretrained(args.base, revision=args.revision, dtype=torch.float32)
    model.to("cuda" if torch.cuda.is_available() else "cpu")
    train(model, proc, args, read_list(args.train, args.limit), read_list(args.valid))


if __name__ == "__main__":
    main()
