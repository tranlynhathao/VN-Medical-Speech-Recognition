"""Transcribe a list of recordings with one speech model and keep every line as soon as it is done.

Usage: python transcribe.py MODEL LIST.tsv AUDIO_DIR OUT.jsonl [--batch 16] [--limit N]
LIST.tsv has two columns, id and seconds; the recording of an id is AUDIO_DIR/<id>.flac at 16 kHz.
Stops and starts again safely: lines already in OUT.jsonl are not done twice.
"""

import argparse
import json
import time
from pathlib import Path

import soundfile as sf
import torch

MODELS = {
    "cohere-nano": ("CohereLabs/cohere-transcribe-2.0-nano", "d99838e261"),
    "cohere-2b": ("CohereLabs/cohere-transcribe-2.0", "e7a14c4762"),
    "qwen3-asr-0.6b": ("Qwen/Qwen3-ASR-0.6B-hf", "7f1569a48a"),
    "qwen3-asr-1.7b": ("Qwen/Qwen3-ASR-1.7B-hf", "bcd2b5b7f3"),
    "whisper-turbo": ("openai/whisper-large-v3-turbo", "41f01f3fe8"),
    "whisper-large-v3": ("openai/whisper-large-v3", None),
    "chunkformer": ("khanhld/chunkformer-rnnt-large-vie", "9863592e00d6c02634c4ce2db8a4f3414f1ba7d6"),
}


def load(name: str, device: str, language: str | None = "vi", weights: str | None = None):
    """Return a function from a list of file paths to a list of texts."""
    repo, rev = (weights, None) if weights else MODELS[name]
    if name == "chunkformer":
        from chunkformer import ChunkFormerModel

        model = ChunkFormerModel.from_pretrained(repo, revision=rev).to(device).eval()
        args = {"chunk_size": 64, "left_context_size": 128, "right_context_size": 128, "total_batch_duration": 600}
        return lambda paths: list(model.batch_decode(audio_paths=[str(p) for p in paths], **args))

    import transformers as tf

    kind = {"cohere": tf.AutoModelForSpeechSeq2Seq, "whisper": tf.AutoModelForSpeechSeq2Seq}
    cls = kind.get(name.split("-")[0]) or tf.AutoModelForMultimodalLM
    dtype = (
        torch.bfloat16
        if device == "cuda" and torch.cuda.is_bf16_supported(including_emulation=False)
        else torch.float16
    )
    proc = tf.AutoProcessor.from_pretrained(repo, revision=rev)
    model = cls.from_pretrained(repo, revision=rev, dtype=dtype).to(device).eval()

    def run(paths):
        wavs = [sf.read(p, dtype="float32")[0] for p in paths]
        if name.startswith("whisper"):
            x = proc(wavs, sampling_rate=16000, return_tensors="pt", return_attention_mask=True).to(device, dtype)
            out = model.generate(**x, language="vi", task="transcribe", max_new_tokens=220)
            return proc.batch_decode(out, skip_special_tokens=True)
        x = proc.apply_transcription_request(wavs, language=language).to(device, dtype)
        out = model.generate(**x, max_new_tokens=256)
        if name.startswith("qwen"):
            return proc.decode(out[:, x["input_ids"].shape[1] :], return_format="transcription_only")
        return proc.decode(out, skip_special_tokens=True, audio_chunk_index=x["audio_chunk_index"])

    return run


def fitting(run, paths: list, size: int) -> tuple[list[str], int]:
    """Transcribe the first `size` paths, or fewer when they do not fit in memory. Returns the texts and the size that fits."""
    while True:
        try:
            return run(paths[:size]), size
        except torch.cuda.OutOfMemoryError:
            if size == 1:
                raise
        torch.cuda.empty_cache()
        size = min(size, len(paths)) // 2 or 1


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("model", choices=MODELS)
    a.add_argument("list", type=Path)
    a.add_argument("audio", type=Path)
    a.add_argument("out", type=Path)
    a.add_argument("--batch", type=int, default=16)
    a.add_argument("--limit", type=int)
    a.add_argument(
        "--language",
        default="vi",
        type=lambda s: None if s == "auto" else s,
        help="Cohere and Qwen only; 'auto': the model finds it",
    )
    a.add_argument("--weights", help="folder of a fine-tuned model of this kind")
    a = a.parse_args()
    items = [x.split("\t") for x in a.list.read_text().splitlines()][: a.limit]
    done = {json.loads(x)["id"] for x in a.out.read_text().splitlines()} if a.out.exists() else set()
    todo = sorted((x for x in items if x[0] not in done), key=lambda x: -float(x[1]))
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    run = load(a.model, device, a.language, a.weights)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    start = time.time()
    with a.out.open("a") as f, torch.inference_mode():
        at, size = 0, a.batch  # the longest clips come first, so a size that fits once fits to the end
        while at < len(todo):
            ids = [x[0] for x in todo[at : at + size]]
            texts, size = fitting(run, [a.audio / f"{k}.flac" for k in ids], size)
            for k, text in zip(ids[:size], texts, strict=True):
                f.write(json.dumps({"id": k, "text": text}, ensure_ascii=False) + "\n")
            f.flush()
            at += len(texts)
    took, audio = time.time() - start, sum(float(x[1]) for x in todo)
    print(
        json.dumps(
            {
                "model": a.model,
                "device": device,
                "clips": len(todo),
                "batch": size,
                "audio_s": round(audio),
                "seconds": round(took, 1),
                "times_real_time": round(audio / max(took, 1e-9), 1),
                "gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if device == "cuda" else None,
                "torch": torch.__version__,
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
