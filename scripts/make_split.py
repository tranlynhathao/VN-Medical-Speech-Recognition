"""Write the channel-separated split and a table of what it holds.

Usage: python make_split.py WORK_DIR   (reads meta/, writes meta/split.csv)
"""

import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path

from medasr.split import group_of, split_rows

OFFICIAL = {"train": "train", "valid": "valid", "test": "test", "hard": "hard"}


def main() -> None:
    meta = Path(sys.argv[1]) / "meta"
    channels = json.loads((meta / "channels.json").read_text())
    rows = []
    for name in OFFICIAL:
        with open(meta / f"{name}_set.csv", encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                m = re.search(r"(?:v=|be/|shorts/)([\w-]{11})", r["original_video_link"])
                video = m.group(1) if m else r["original_video_link"]
                rows.append(
                    {
                        "id": f"{name}/{r['segment_id']}",
                        "video": video,
                        "text": r["segment_text"],
                        "official": name,
                        "terms": r["cs_terms_list"],
                        "seconds": int(r["duration_seconds"]),
                    }
                )
    side = split_rows(rows, channels)
    train_groups = {group_of(r["video"], channels) for r in rows if side[r["id"]] == "train"}
    with open(meta / "split.csv", "w", newline="") as f:
        w = csv.DictWriter(f, ["id", "split", "official", "video", "group", "new_group", "seconds", "terms", "text"])
        w.writeheader()
        for r in rows:
            g = group_of(r["video"], channels)
            w.writerow({**r, "split": side[r["id"]], "group": g, "new_group": int(g not in train_groups)})
    for s in ("train", "valid", "test", "hard", "dropped"):
        k = [r for r in rows if side[r["id"]] == s]
        g = Counter(group_of(r["video"], channels) for r in k)
        new = sum(group_of(r["video"], channels) not in train_groups for r in k)
        terms = {t.strip().lower() for r in k for t in r["terms"].split(";")}
        print(
            f"{s:8}{len(k):6} rows {sum(r['seconds'] for r in k) / 3600:6.2f} h {len({r['video'] for r in k}):5} videos "
            f"{len(g):5} channels, largest {max(g.values(), default=0):4}, {len(terms):4} terms, {new:5} rows from channels not in train"
        )


if __name__ == "__main__":
    main()
