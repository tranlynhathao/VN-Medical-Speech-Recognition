import pytest

from medasr.heard import absent_words, cut_text, missing_tail


@pytest.mark.parametrize(
    "hyp,n",
    [
        ("chẩn đoán amip âm tính", 0),
        ("chẩn đoán amip", 2),
        ("chẩn đoán a mít âm", 1),
        ("chẩn đoán amip âm tinh", 0),
        ("", 5),
    ],
)
def test_missing_tail(hyp, n):
    assert missing_tail("Chẩn đoán amip âm tính.", hyp) == n


def test_one_model_hearing_the_word_is_enough():
    assert absent_words("Chẩn đoán amip âm tính.", ["chẩn đoán amip", "chẩn đoán amip âm"]) == 1


@pytest.mark.parametrize(
    "n,text",
    [
        (0, "Liều 1.000 mg, ngày hai lần."),
        (2, "Liều 1.000 mg, ngày"),
        (3, "Liều 1.000 mg"),
        (4, "Liều 1.000"),
        (7, ""),
        (5, "Liều"),
    ],
)
def test_cut_text_keeps_the_writing_and_never_half_a_number(n, text):
    assert cut_text("Liều 1.000 mg, ngày hai lần.", n) == text
