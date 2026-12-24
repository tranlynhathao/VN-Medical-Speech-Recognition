"""Split the utterances so that no channel, and no video, stands in two of train, valid and test."""

import random
from collections import defaultdict

from .text import normalize


def group_of(video: str, channels: dict) -> str:
    """The channel of a video; a video whose channel is unknown is its own group."""
    channel = channels.get(video) or ""
    return channel if channel.startswith("http") else f"video:{video}"


def split_rows(rows: list[dict], channels: dict, share: float = 0.1, seed: int = 0) -> dict[str, str]:
    """rows: id, video, text, official (train, valid, test or hard). Returns id -> train, valid, test, hard or dropped."""
    hard_videos = {r["video"] for r in rows if r["official"] == "hard"}
    out = {r["id"]: "hard" for r in rows if r["official"] == "hard"}
    groups = defaultdict(list)
    for r in rows:
        if r["official"] == "hard":
            continue
        if r["video"] in hard_videos:
            out[r["id"]] = "dropped"
        else:
            groups[group_of(r["video"], channels)].append(r)
    total = sum(len(g) for g in groups.values())
    names = sorted(groups)
    random.Random(seed).shuffle(names)
    # A channel larger than a tenth of a held-out set would dominate its score, so it goes to train.
    cap = share * total / 10
    want = {"test": share * total, "valid": share * total}
    for name in names:
        size = len(groups[name])
        side = next((s for s in want if size <= cap and want[s] > 0), "train")
        if side != "train":
            want[side] -= size
        out.update({r["id"]: side for r in groups[name]})
    held = {normalize(r["text"]) for r in rows if out[r["id"]] in ("valid", "test", "hard")}
    for r in rows:
        if out[r["id"]] == "train" and normalize(r["text"]) in held:
            out[r["id"]] = "dropped"
    return out
