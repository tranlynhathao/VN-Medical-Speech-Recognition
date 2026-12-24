"""Put fine-tuned weights into the published browser version of the model.

    python scripts/to_browser.py ONNX_REPO BASE.safetensors TUNED.safetensors OUT [--kinds q4f16 q4]

The graphs stay as published (onnx-community/cohere-transcribe-2.0-nano-ONNX). Every weight of the full-precision graphs is
first found by its value in the base checkpoint, which tells how it was made: as it is, transposed, as a column, or a
convolution joined with its batch norm. The same is then done with the tuned checkpoint. Before anything is written, the recipe has to
rebuild the published 4-bit files from the base checkpoint.
"""

import argparse
import hashlib
import json
import math
import shutil
from pathlib import Path

import numpy as np
import onnx
from safetensors import safe_open

GRAPHS = ("encoder_model", "decoder_model_merged")
TYPES = {
    onnx.TensorProto.FLOAT: np.float32,
    onnx.TensorProto.FLOAT16: np.float16,
    onnx.TensorProto.UINT8: np.uint8,
    onnx.TensorProto.INT64: np.int64,
}
EPS = 1e-5  # of the batch norm


class Checkpoint:
    def __init__(self, path):
        self.file = safe_open(path, "pt")
        self.stored = {
            name.removeprefix("model."): name for name in self.file.keys()
        }  # transformers saves with the prefix, Cohere without
        self.names = {n for n in self.stored if not n.startswith("preprocessor.")}  # the mel filters are not learned

    def __getitem__(self, name):
        return self.file.get_tensor(self.stored[name]).float().numpy()

    def joined(self, layer):
        """The depthwise convolution of a layer with its batch norm folded in: weight and bias."""
        at = f"encoder.layers.{layer}.conv."
        w, b = self[at + "depthwise_conv.weight"], self[at + "depthwise_conv.bias"]
        gain = self[at + "batch_norm.weight"] / np.sqrt(self[at + "batch_norm.running_var"] + EPS)
        return w * gain[:, None, None], (b - self[at + "batch_norm.running_mean"]) * gain + self[at + "batch_norm.bias"]

    def make(self, how):
        kind, name = how
        if kind.startswith("joined"):
            return self.joined(name)[kind == "joined bias"]
        x = self[name]
        return x.T if kind == "transposed" else x[:, None] if kind == "a column" else x


def tensors(graph_file):
    """Name -> array of every weight, read from the disk only when used."""
    model = onnx.load(graph_file, load_external_data=False)
    out = {}
    for t in model.graph.initializer:
        dtype, where = TYPES[t.data_type], {e.key: e.value for e in t.external_data}
        if where:
            out[t.name] = np.memmap(
                graph_file.parent / where["location"], dtype, "r", int(where.get("offset", 0)), tuple(t.dims)
            )
        else:
            out[t.name] = onnx.numpy_helper.to_array(t)
    return model, out


def key(x):
    return x.shape, hashlib.sha256(np.ascontiguousarray(x, np.float32).tobytes()).hexdigest()


def recipe(full, base):
    """How each weight of the full-precision graph is made from the checkpoint: {name: (kind, checkpoint name)}."""
    table = {}
    for name in sorted(base.names):
        if name.endswith("num_batches_tracked"):
            continue
        x = base[name]
        table.setdefault(key(x), ("as it is", name))
        if x.ndim == 2:
            table.setdefault(key(x.T), ("transposed", name))
        if x.ndim == 1:
            table.setdefault(key(x[:, None]), ("a column", name))
    folds = {}
    for layer in range(sum(n.endswith("depthwise_conv.weight") for n in base.names)):
        w, b = base.joined(layer)
        folds["joined weight", layer], folds["joined bias", layer] = w, b
    found, rest = {}, []
    for name, x in full.items():
        if x.dtype != np.float32:
            continue
        how = table.get(key(x)) or next(
            (h for h, y in folds.items() if y.shape == x.shape and np.allclose(x, y, rtol=1e-4, atol=1e-7)), None
        )
        if how:
            found[name] = how
        else:
            rest.append((name, x.shape, float(np.ravel(x)[0])))
    return found, rest


def four_bits(w, block=32):
    """onnxruntime's symmetric 4-bit code of a weight of shape (inputs, outputs): codes and scales by output and block."""
    k, n = w.shape
    x = np.zeros((n, math.ceil(k / block) * block), np.float32)
    x[:, :k] = w.T
    x = x.reshape(n, -1, block)
    low, high = x.min(-1), x.max(-1)
    top = np.where(np.abs(high) > np.abs(low), high, low)  # the negative one when both ends are as far from zero
    scale = top / np.float32(-8)
    inverse = np.divide(np.float32(1), scale, out=np.zeros_like(scale), where=scale != 0)
    q = np.clip(np.floor(x * inverse[..., None] + np.float32(8.5)), 0, 15).astype(np.uint8)
    return q[..., 0::2] | (q[..., 1::2] << 4), scale


def rebuilt(name, like, made):
    """The weight `name` of a small graph from the checkpoint, or None for a constant of the graph."""
    for end, part in (("_Q4", 0), ("_scales", 1)):
        if name.endswith(end) and name[: -len(end)] in made.how:
            return four_bits(made(name[: -len(end)]))[part].reshape(like.shape).astype(like.dtype)
    return made(name).astype(like.dtype) if name in made.how else None


class Made:
    def __init__(self, checkpoint, how):
        self.checkpoint, self.how, self.last = checkpoint, how, (None, None)

    def __call__(self, name):
        if self.last[0] != name:
            self.last = name, self.checkpoint.make(self.how[name])
        return self.last[1]


def off(a, b):
    """The share of the values of a rebuilt weight that are not the published ones, one unit in the last place allowed."""
    if a.dtype == np.uint8:
        return float(np.mean(a != b))
    return float(
        np.mean(
            ~np.isclose(
                a.astype(np.float32), b.astype(np.float32), rtol=2e-3 if a.dtype == np.float16 else 1e-4, atol=1e-7
            )
        )
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("onnx_repo", type=Path)
    p.add_argument("base", type=Path)
    p.add_argument("tuned", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--kinds", nargs="+", default=["q4f16", "q4"])
    a = p.parse_args()
    base, tuned = Checkpoint(a.base), Checkpoint(a.tuned)
    assert base.names == tuned.names, base.names ^ tuned.names
    report, used = {}, set()
    for graph in GRAPHS:
        _, full = tensors(a.onnx_repo / "onnx" / f"{graph}.onnx")
        how, rest = recipe(full, base)
        used |= {name for _, name in how.values()}
        print(graph, len(how), "weights found,", len(rest), "constants of the graph", rest[:12], flush=True)
        for kind in a.kinds:
            source = a.onnx_repo / "onnx" / f"{graph}_{kind}.onnx"
            model, small = tensors(source)
            old, new = Made(base, how), Made(tuned, how)
            bad = {n: off(y, x) for n, x in small.items() if (y := rebuilt(n, x, old)) is not None and off(y, x) > 0}
            report[f"{graph}_{kind}"] = {"weights": len(small), "not as published": bad}
            print(
                graph,
                kind,
                "rebuilt from the base checkpoint; weights that differ from the published file:",
                len(bad),
                list(bad.items())[:5],
                flush=True,
            )
            if any(v > 1e-3 for v in bad.values()):
                raise SystemExit("The recipe does not rebuild the published file.")
            target = a.out / "onnx"
            target.mkdir(parents=True, exist_ok=True)
            for data in source.parent.glob(f"{source.name}_data*"):
                shutil.copyfile(data, target / data.name)
            changed = 0
            for t in model.graph.initializer:
                x = rebuilt(t.name, small[t.name], new)
                if x is None:
                    continue
                changed += 1
                where = {e.key: e.value for e in t.external_data}
                if where:
                    np.memmap(target / where["location"], x.dtype, "r+", int(where.get("offset", 0)), x.shape)[...] = x
                else:
                    t.CopyFrom(onnx.numpy_helper.from_array(x, t.name))
            onnx.save(model, target / source.name)
            report[f"{graph}_{kind}"]["replaced"] = changed
            print(graph, kind, changed, "weights replaced", flush=True)
    left = sorted(n for n in base.names - used if "batch_norm" not in n and "depthwise_conv" not in n)
    print("checkpoint weights that no graph holds:", left)
    for name in (
        "config.json",
        "generation_config.json",
        "preprocessor_config.json",
        "processor_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "chat_template.jinja",
        "alignment_tokenizer/tokenizer.json",
        "alignment_tokenizer/tokenizer_config.json",
    ):
        (a.out / name).parent.mkdir(exist_ok=True)
        shutil.copyfile(a.onnx_repo / name, a.out / name)
    files = {
        str(f.relative_to(a.out)): hashlib.sha256(f.read_bytes()).hexdigest()
        for f in sorted((a.out / "onnx").iterdir())
    }
    (a.out / "MADE.json").write_text(json.dumps({"report": report, "left": left, "sha256": files}, indent=1) + "\n")


if __name__ == "__main__":
    main()
