import pytest

from medasr.score import paired_interval, score_row, summary, term_positions
from medasr.text import normalize, number_words


@pytest.mark.parametrize(
    "n,words",
    [
        (0, "không"),
        (5, "năm"),
        (10, "mười"),
        (15, "mười lăm"),
        (21, "hai mươi mốt"),
        (24, "hai mươi bốn"),
        (100, "một trăm"),
        (105, "một trăm lẻ năm"),
        (115, "một trăm mười lăm"),
        (1000, "một nghìn"),
        (1005, "một nghìn không trăm lẻ năm"),
        (2026, "hai nghìn không trăm hai mươi sáu"),
        (1500000, "một triệu năm trăm nghìn"),
    ],
)
def test_numbers(n, words):
    assert number_words(n) == words


@pytest.mark.parametrize(
    "a,b",
    [
        ("Liều 1.000 mg", "liều một nghìn mg"),
        ("tăng 5%", "tăng năm phần trăm"),
        ("37,5 độ", "ba mươi bảy phẩy năm độ"),
        ("37.5 độ", "37,5 độ"),
        ("Omega-3", "omega ba"),
        ("E.coli", "E. coli"),
        ("hoà, khoẻ, thuý", "hòa khỏe thúy"),
        ("vitamin B12", "vitamin b12"),
        ("một ngàn", "1000"),
        ("0,05", "không phẩy không năm"),
        ("hai trăm linh năm", "205"),
    ],
)
def test_same_meaning_same_text(a, b):
    assert normalize(a) == normalize(b)


def test_tone_moves_only_in_open_syllables():
    assert normalize("hoàn quý toán") == "hoàn quý toán"


def test_different_doses_stay_different():
    assert normalize("5 mg") != normalize("50 mg")


def test_terms():
    ref = normalize("Hormone testosterone và E.coli").split()
    assert term_positions(ref, ["testosteron", "E. coli"]) == [[1], [3, 4]]


def test_row_counts():
    r = score_row("Bệnh do cytokine gây ra.", "bệnh do xi tô kin gây ra", "cytokin")
    assert (r["words"], r["errors"], r["terms"], r["terms_right"], r["term_word_errors"]) == (5, 3, 1, 0, 1)
    assert score_row("a b", "", "a")["errors"] == 2


def test_perfect_and_interval():
    good = [score_row("insulin tốt", "Insulin tốt!", "insulin")] * 4
    bad = [score_row("insulin tốt", "in su lin tốt", "insulin")] * 4
    assert summary(good) == {"wer": 0, "heard_wer": 0, "last_missing": 0, "term_wer": 0, "terms_right": 1}
    d, lo, hi = paired_interval(good, bad, ["v1", "v1", "v2", "v3"], "terms_right", draws=200)
    assert d == lo == hi == 1


@pytest.mark.parametrize(
    "hyp,errors,heard,missing",
    [
        ("chẩn đoán amip âm", 1, 0, 1),
        ("chẩn đoán amip âm tính", 0, 0, 0),
        ("chẩn đoán amip âm tinh nhé", 2, 0, 0),
        ("ờ chẩn đoán amip âm", 2, 1, 1),
        ("chẩn đoán âm", 2, 1, 1),
    ],
)
def test_last_word_cut_off(hyp, errors, heard, missing):
    r = score_row("Chẩn đoán amip âm tính.", hyp, "amip")
    assert (r["errors"], r["heard_errors"], r["last_missing"], r["heard_words"]) == (errors, heard, missing, 4)


def test_a_word_written_inside_a_term_breaks_it():
    ref, terms = "bệnh type two diabetes nặng", "type two diabetes"
    assert score_row(ref, "bệnh type two diabetes nặng", terms)["terms_right"] == 1
    assert score_row(ref, "bệnh type severe two diabetes nặng", terms)["terms_right"] == 0
    assert score_row(ref, "bệnh có type two diabetes rất nặng", terms)["terms_right"] == 1
