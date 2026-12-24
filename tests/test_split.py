from collections import defaultdict

from medasr.split import split_rows


def rows():
    out = [
        {"id": f"{v}-{i}", "video": f"v{v}", "text": f"câu {v} {i}", "official": "train"}
        for v in range(300)
        for i in range(1 + v % 4)
    ]
    out += [
        {"id": "h1", "video": "v7", "text": "câu khó", "official": "hard"},
        {"id": "h2", "video": "x", "text": "câu 250 0", "official": "hard"},
    ]
    return out


CHANNELS = {f"v{v}": f"https://c/{v // 3}" for v in range(270)} | {"v280": "unavailable:404"}


def test_no_channel_in_two_sets_and_hard_videos_leave():
    side = split_rows(rows(), CHANNELS)
    seen = defaultdict(set)
    for r in rows():
        if side[r["id"]] in ("train", "valid", "test"):
            seen[CHANNELS.get(r["video"], r["video"])].add(side[r["id"]])
    assert all(len(s) == 1 for c, s in seen.items() if c != "unavailable:404")
    assert {side[r["id"]] for r in rows() if r["video"] == "v7"} == {"hard", "dropped"}


def test_same_sentence_as_hard_is_not_trained_on():
    assert split_rows(rows(), CHANNELS)["250-0"] != "train"


def test_sizes_and_repeatability():
    a = split_rows(rows(), CHANNELS)
    assert a == split_rows(rows(), CHANNELS)
    n = len(rows())
    for s in ("valid", "test"):
        assert 0.09 < sum(v == s for v in a.values()) / n < 0.12
