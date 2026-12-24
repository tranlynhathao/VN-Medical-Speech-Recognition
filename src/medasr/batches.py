"""Pieces of the training loop that do not need a model: batches, feature masking and the learning-rate curve."""

import math
import random

import torch


def make_batches(seconds: list[float], batch_seconds: float, seed: int, epoch: int) -> list[list[int]]:
    """Indices grouped so that clips of similar length share a batch and a batch is at most `batch_seconds` once padded.

    The order depends only on `seed` and `epoch`, so a run that stops continues with the same batches.
    """
    rng = random.Random(f"{seed}-{epoch}")
    order = sorted(range(len(seconds)), key=lambda i: seconds[i] * rng.uniform(0.9, 1.1))
    out, now = [], []
    for i in order:
        longest = max([seconds[i], *(seconds[j] for j in now)])
        if now and longest * (len(now) + 1) > batch_seconds:
            out.append(now)
            now = []
        now.append(i)
    out += [now] if now else []
    rng.shuffle(out)
    return out


def mask_features(
    x: torch.Tensor,
    frames: torch.Tensor,
    rng: torch.Generator,
    freq: int = 27,
    time: float = 0.05,
    freq_masks: int = 2,
    time_masks: int = 5,
) -> torch.Tensor:
    """SpecAugment on (clips, frames, mel bins): whole bands and short stretches are set to the clip's mean.

    A time mask covers at most `time` of the clip, so a short clip never loses a whole word to one long mask.
    """
    x = x.clone()
    draw = lambda top: int(torch.randint(0, max(top, 0) + 1, (1,), generator=rng))  # noqa: E731
    for i, n in enumerate(frames.tolist()):
        fill = x[i, :n].mean()
        for _ in range(freq_masks):
            width = draw(min(freq, x.shape[2] - 1))
            start = draw(x.shape[2] - width)
            x[i, :n, start : start + width] = fill
        for _ in range(time_masks):
            width = draw(int(n * time))
            start = draw(n - width)
            x[i, start : start + width] = fill
    return x


def rate_factor(step: int, total: int, warmup: int) -> float:
    """Straight rise to 1 over `warmup` steps, then a cosine down to 0 at `total`."""
    if step < warmup:
        return (step + 1) / warmup
    return 0.5 * (1 + math.cos(math.pi * min(1.0, (step - warmup) / max(1, total - warmup))))
