import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from final_score import decide, locked  # noqa: E402


def result(wer: tuple, terms=(5.0, 1.0, 9.0), larger=(0.0, -1.0, 1.0)) -> dict:
    rows = {
        ("original_4bit", "wer"): wer,
        ("original_4bit", "terms_right"): terms,
        ("larger", "wer"): larger,
        ("larger_unlooped", "wer"): larger,
    }
    return {
        "differences": [
            {"other": o, "view": "in_recording", "rate": r, "points": p, "low": lo, "high": hi}
            for (o, r), (p, lo, hi) in rows.items()
        ]
    }


def made(wer=(-2.0, -3.0, -1.0), confused=(1, 1), lost=0.0, safe=True, **more) -> dict:
    pairs = [{"confused": confused[0], "confused_untrained": 0}, {"confused": confused[1], "confused_untrained": 0}]
    return decide(
        result(wer, **more),
        pairs,
        {"wer": {"ours_4bit": 10.0 + lost, "original_4bit": 10.0}},
        {"safe": safe, "worse": []},
    )


def test_rows_from_the_top():
    assert made()["row"] == 2 and made()["show_on_page"]
    assert (
        made(confused=(2, 1))["row"] == 1 and not made(confused=(2, 1))["show_on_page"]
    )  # both sets together, over a better WER
    assert made(safe=False)["row"] == 1 and not made(safe=False)["show_on_page"]  # a lost name blocks whatever the WER
    assert made(wer=(-0.5, -1.5, 0.5))["row"] == 3
    assert made(wer=(2.0, 1.0, 3.0))["row"] == 4
    assert not made(lost=10.5)["show_on_page"] and made(lost=10.0)["show_on_page"]


def test_claims_need_the_whole_interval():
    assert made()["may_say_terms_better"] and not made(terms=(3.0, -0.1, 6.0))["may_say_terms_better"]
    assert not made()["may_say_better_than_larger"] and made(larger=(-2.0, -3.0, -0.1))["may_say_better_than_larger"]


def test_a_changed_file_stops_the_scoring(tmp_path):
    f, lock = tmp_path / "a.txt", tmp_path / "lock.json"
    f.write_text("a")
    lock.write_text(json.dumps({str(f): "ca978112ca1bbdcafac231b39a23dc4da786eff8147c4e72b9807785afee48bb"}))
    locked(lock)
    f.write_text("b")
    with pytest.raises(SystemExit):
        locked(lock)
