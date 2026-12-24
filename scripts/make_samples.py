"""Put the sample recordings on the page, with what each model wrote in the browser version.

python make_samples.py WORK_DIR OURS.jsonl BASE.jsonl WEB_DIR
    The two files come from web/tools/transcribe.mjs. No sample was used in training (all are from the validation videos).
"""

import argparse
import csv
import json
import subprocess
from pathlib import Path

from compare import load_table
from report import references

from medasr.heard import cut_text

SAMPLES = {
    "train/Med_CS-1975-27": ("Vi khuẩn Klebsiella", "Viết sai tên vi khuẩn và tên xét nghiệm urease"),
    "train/Med_CS-515-7": ("Thiếu hemoglobin", "Đúng thalassemia, sai một trong hai chỗ hemoglobin"),
    "train/Med_CS-812-3": ("Men tiêu hoá", "Protease, gluten, casein"),
    "train/Med_CS-1186-4": ("Enzym chống oxy hoá", "Mẫu khó: sai ba tên enzym và thiếu “catalase”"),
}


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for name in ("work", "ours", "base", "web"):
        a.add_argument(name, type=Path)
    a = a.parse_args()
    refs = {k: r for k, r in references(a.work).items() if r["split"] == "valid"}
    absent = load_table(a.work / "meta/absent_valid.tsv", refs)
    said = {
        k: {r["id"]: r["words"] for r in map(json.loads, p.read_text(encoding="utf-8").splitlines())}
        for k, p in (("ours", a.ours), ("base", a.base))
    }
    videos = {}
    for part in ("train", "test", "hard"):
        with open(a.work / f"meta/{part}_set.csv", encoding="utf-8") as f:
            videos |= {f"{part}/{r['segment_id']}": r for r in csv.DictReader(f)}
    (a.web / "samples").mkdir(exist_ok=True)
    out = []
    for i, (title, about) in SAMPLES.items():
        name = i.split("-", 1)[1] + ".m4a"
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-i",
                a.work / "flac" / f"{i}.flac",
                "-c:a",
                "aac",
                "-b:a",
                "64k",
                "-map_metadata",
                "-1",
                a.web / "samples" / name,
            ],
            check=True,
        )
        v = videos[i]
        out.append(
            {
                "id": i,
                "title": title,
                "about": about,
                "file": name,
                "seconds": round(float(v["duration_seconds"]), 1),
                "from": f"ViMedCSS, video “{v['original_video_title'].strip()}”",
                "video": v["original_video_link"],
                "human": cut_text(refs[i]["text"], absent[i]),
                "ours": said["ours"][i],
                "base": said["base"][i],
            }
        )
    (a.web / "samples/samples.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(*(f"{s['title']}: {s['human']}" for s in out), sep="\n")


if __name__ == "__main__":
    main()
