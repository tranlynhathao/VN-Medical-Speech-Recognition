import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
from doubt import judge, table


def test_substituted_and_added_words_are_wrong_and_missing_ones_mark_nothing():
    assert judge("dùng colistin mỗi ngày", ["Dùng", "cholestine", "mỗi", "à", "ngày."]) == [
        False,
        True,
        False,
        True,
        False,
    ]
    assert judge("dùng colistin mỗi ngày", ["Dùng", "ngày."]) == [False, False]
    assert judge("dùng", []) == []


def test_shares():
    rows = [(True, 0.1), (True, 0.9), (False, 0.2), (False, 0.95)]
    assert table(rows, [0.5, 0.05]) == [
        {"below": 0.5, "marked": 0.5, "marked_that_are_wrong": 0.5, "wrong_that_are_marked": 0.5},
        {"below": 0.05, "marked": 0.0, "marked_that_are_wrong": 0.0, "wrong_that_are_marked": 0.0},
    ]
