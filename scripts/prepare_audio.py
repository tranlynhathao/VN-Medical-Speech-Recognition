"""Turn the ViMedCSS parquet shards into 16 kHz mono FLAC files, one shard at a time.

Usage: python prepare_audio.py WORK_DIR
Safe to stop and start again: a finished shard leaves a marker in flac/.
"""

import io
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import soxr

REV = "b6959a18a08739464733930a872e7125c03e6558"
BASE = f"https://huggingface.co/datasets/tensorxt/ViMedCSS/resolve/{REV}/data"
SHARDS = {"hard": 2, "test": 5, "validation": 5, "train": 30}
RATE = 16000


def fetch(work: Path, name: str) -> Path:
    path = work / "parquet" / name
    part = path.with_suffix(".part")
    if not path.exists():
        cmd = ["curl", "-sSL", "--fail", "--retry", "5", "-C", "-", "-o", str(part), f"{BASE}/{name}"]
        subprocess.run(cmd, check=True)
        part.rename(path)
    return path


def convert(work: Path, split: str, path: Path) -> None:
    out = work / "flac" / split
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for batch in pq.ParquetFile(path).iter_batches(batch_size=16, columns=["segment_id", "audio"]):
        for row in batch.to_pylist():
            wav, rate = sf.read(io.BytesIO(row["audio"]["bytes"]), dtype="float32", always_2d=True)
            mono = wav.mean(axis=1)
            if rate != RATE:
                mono = soxr.resample(mono, rate, RATE)
            peak = float(np.abs(mono).max()) if len(mono) else 0.0
            sf.write(out / f"{row['segment_id']}.flac", np.clip(mono, -1, 1), RATE, subtype="PCM_16")
            rows.append(
                {"id": row["segment_id"], "seconds": round(len(mono) / RATE, 3), "rate": rate, "peak": round(peak, 4)}
            )
    marker = work / "flac" / f"{path.stem}.json"
    marker.write_text(json.dumps(rows))


def main() -> None:
    work = Path(sys.argv[1])
    todo = [(s, f"{s}-{i:05d}-of-{n:05d}.parquet") for s, n in SHARDS.items() for i in range(n)]
    todo = [(s, f) for s, f in todo if not (work / "flac" / f"{Path(f).stem}.json").exists()]
    with ThreadPoolExecutor(1) as ahead:
        nxt = ahead.submit(fetch, work, todo[0][1]) if todo else None
        for k, (split, _) in enumerate(todo):
            path = nxt.result()
            if k + 1 < len(todo):
                nxt = ahead.submit(fetch, work, todo[k + 1][1])
            convert(work, split, path)
            path.unlink()
            print(f"{k + 1}/{len(todo)} {path.name}", flush=True)


if __name__ == "__main__":
    main()
