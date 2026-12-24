"""Weights between a base model and its fine-tuned copy: base + SHARE x (tuned - base).

Usage: python blend.py BASE TUNED_DIR OUT_DIR SHARE [--revision SHA]
A share below 1 gives back part of what the training forgot (Wortsman et al., Robust fine-tuning of zero-shot models, CVPR 2022).
"""

import argparse
from pathlib import Path

import torch


@torch.no_grad()
def blend(base, tuned, share: float) -> None:
    """Changes `tuned` in place. Both must hold the same tensors."""
    a, b = base.state_dict(), tuned.state_dict()
    if a.keys() != b.keys():
        raise SystemExit(f"not the same model: {sorted(a.keys() ^ b.keys())[:3]}")
    done = set()  # tied weights appear under two names
    for k, w in b.items():
        if w.is_floating_point() and w.data_ptr() not in done:
            done.add(w.data_ptr())
            w.copy_(a[k] + share * (w - a[k]))


def main() -> None:
    import transformers as tf

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("base")
    p.add_argument("tuned", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("share", type=float)
    p.add_argument("--revision")
    a = p.parse_args()
    base = tf.AutoModelForSpeechSeq2Seq.from_pretrained(a.base, revision=a.revision, dtype=torch.float32)
    tuned = tf.AutoModelForSpeechSeq2Seq.from_pretrained(a.tuned, dtype=torch.float32)
    blend(base, tuned, a.share)
    tuned.save_pretrained(a.out)
    tf.AutoProcessor.from_pretrained(a.tuned).save_pretrained(a.out)
    print("written", a.out)


if __name__ == "__main__":
    main()
