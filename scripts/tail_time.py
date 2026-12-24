"""How much sound is left after the last kept word of a shortened reference.

Usage: python tail_time.py WORK_DIR SPLIT TABLE.tsv OUT.jsonl [--batch 16] [--limit N] [--control]
The kept words are aligned with the recording by the word-time head of the untrained Cohere model. "loud_after" is the
time after the last kept word in which the sound is within 25 dB of the level of the kept speech. A cut word that was
really spoken needs about 0.2 s or more, so a long loud_after per cut word points at a word that should not have been cut.
--control takes clips whose reference is complete and cuts one word from it, to show what a wrong cut looks like.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from compare import load_table
from report import references

from medasr.heard import cut_text

REPO, REVISION = "CohereLabs/cohere-transcribe-2.0-nano", "d99838e261"


def loud_seconds(
    wav: np.ndarray, start: float, speech: tuple[float, float], rate: int = 16000, frame: int = 320
) -> float:
    n = len(wav) // frame
    level = 10 * np.log10((wav[: n * frame].reshape(n, frame) ** 2).mean(1) + 1e-10)
    at = np.arange(n) * frame / rate
    inside = level[(at >= speech[0]) & (at < speech[1])]
    return float((level[at >= start] > np.median(inside) - 25).sum() * frame / rate) if len(inside) else 0.0


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    a.add_argument("work", type=Path)
    a.add_argument("split")
    a.add_argument("table", type=Path)
    a.add_argument("out", type=Path)
    a.add_argument("--batch", type=int, default=16)
    a.add_argument("--limit", type=int)
    a.add_argument("--control", action="store_true")
    a = a.parse_args()
    import transformers as tf

    refs = {k: r for k, r in references(a.work).items() if r["split"] == a.split}
    absent = load_table(a.table, refs)
    if a.control:
        absent = {i: int(n == 0) for i, n in absent.items()}
    todo = [i for i in sorted(refs) if absent[i] and cut_text(refs[i]["text"], absent[i])][: a.limit]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = (
        torch.bfloat16
        if device == "cuda" and torch.cuda.is_bf16_supported(including_emulation=False)
        else torch.float32
    )
    proc = tf.AutoProcessor.from_pretrained(REPO, revision=REVISION)
    model = tf.AutoModelForSpeechSeq2Seq.from_pretrained(REPO, revision=REVISION, dtype=dtype).to(device).eval()
    rows = []
    with torch.inference_mode():
        for k in range(0, len(todo), a.batch):
            ids = todo[k : k + a.batch]
            wavs = [sf.read(a.work / "flac" / f"{i}.flac", dtype="float32")[0] for i in ids]
            texts = [cut_text(" ".join(refs[i]["text"].split()), absent[i]) for i in ids]
            x = proc.apply_transcription_request(wavs, language="vi").to(device, dtype)
            encoded = model.get_encoder()(
                x["input_features"], attention_mask=x["attention_mask"], output_hidden_states=True
            )
            logits = model.get_alignment_logits(encoded, x["input_features"], x["attention_mask"])
            times = proc.align_word_timestamps(
                texts, logits, x["attention_mask"], language="vi", audio_chunk_index=x["audio_chunk_index"]
            )
            for i, wav, t in zip(ids, wavs, times, strict=True):
                if not t["chunks"]:
                    continue
                first, last = t["chunks"][0]["timestamp"][0], t["chunks"][-1]["timestamp"][1]
                rows.append(
                    {
                        "id": i,
                        "cut": absent[i],
                        "seconds": round(len(wav) / 16000, 2),
                        "last_kept_end": last,
                        "loud_after": round(loud_seconds(wav, last, (first, last)), 2),
                        "unaligned": len(t["unaligned_words"]),
                    }
                )
    a.out.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    per = np.array([r["loud_after"] / r["cut"] for r in rows])
    print(
        json.dumps(
            {
                "clips": len(rows),
                "loud_seconds_per_cut_word": dict(
                    zip(("p10", "p50", "p90"), np.percentile(per, [10, 50, 90]).round(3).tolist(), strict=False)
                ),
                "share_over_0.2_s": round(float((per > 0.2).mean()), 3),
            }
        )
    )


if __name__ == "__main__":
    main()
