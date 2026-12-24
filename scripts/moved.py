"""How far a training moved the weights: per part of the model, the median over its matrices of |trained - base| / |base|.

python moved.py BASE.safetensors TRAINED.safetensors
"""

import json
import sys
from statistics import median

from safetensors import safe_open


def part(name: str) -> str:
    for word, group in (
        ("alignment", "alignment"),
        ("aux_ctc", "alignment"),
        ("embedding", "token embedding"),
        ("cross_attention", "cross-attention"),
    ):
        if word in name:
            return group
    return "encoder" if "encoder." in name else "rest of the decoder"


def main(base: str, trained: str) -> None:
    found = {}
    with safe_open(base, "pt") as a, safe_open(trained, "pt") as b:
        there = set(b.keys())
        for k in a.keys():  # noqa: SIM118
            other = k if k in there else f"model.{k}"
            x = a.get_tensor(k)
            if other in there and x.is_floating_point() and x.ndim > 1:
                x, y = x.float(), b.get_tensor(other).float()
                found.setdefault(part(k), []).append((float((y - x).norm() / x.norm()), float(x.std())))
    out = {
        g: {
            "matrices": len(v),
            "moved": round(median(m for m, _ in v), 4),
            "most": round(max(m for m, _ in v), 4),
            "std": round(median(s for _, s in v), 5),
        }
        for g, v in found.items()
    }
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:3])
