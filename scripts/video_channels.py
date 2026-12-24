"""Look up the YouTube channel of every source video, so splits can keep channels apart.

Usage: python video_channels.py WORK_DIR   (writes meta/channels.json, resumes if stopped)
"""

import csv
import json
import re
import ssl
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def lookup(vid: str) -> str | None:
    link = urllib.parse.quote(f"https://www.youtube.com/watch?v={vid}", safe="")
    url = f"https://www.youtube.com/oembed?format=json&url={link}"
    for wait in (2, 8, 30):
        try:
            with urllib.request.urlopen(url, timeout=20) as r:
                return json.load(r)["author_url"]
        except urllib.error.HTTPError as e:
            if e.code in (400, 401, 403, 404):
                return f"unavailable:{e.code}"
            time.sleep(wait)
        except OSError as e:
            if isinstance(getattr(e, "reason", e), ssl.SSLError):
                raise SystemExit(f"certificate problem, set SSL_CERT_FILE: {e}") from e
            time.sleep(wait)
    return None


def main() -> None:
    meta = Path(sys.argv[1]) / "meta"
    out = meta / "channels.json"
    done = json.loads(out.read_text()) if out.exists() else {}
    ids = set()
    for name in ("train", "valid", "test", "hard"):
        with open(meta / f"{name}_set.csv", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                m = re.search(r"(?:v=|be/|shorts/)([\w-]{11})", row["original_video_link"])
                if m:
                    ids.add(m.group(1))
    todo = sorted(ids - {k for k, v in done.items() if v})
    with ThreadPoolExecutor(4) as pool:
        for i, (vid, channel) in enumerate(zip(todo, pool.map(lookup, todo), strict=False), 1):
            done[vid] = channel
            if i % 100 == 0 or i == len(todo):
                out.write_text(json.dumps(done, indent=0, sort_keys=True))
                print(i, len(todo), flush=True)


if __name__ == "__main__":
    main()
