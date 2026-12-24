import sys
from pathlib import Path

import pytest

from medasr.repair import ballots, decide, respell, swap
from medasr.score import score_row
from medasr.text import normalize

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_votes_are_counted_at_the_place_of_the_word():
    text = "Không cần Inulin, tiêm insulin rồi lại tiêm inulin."
    hyps = ["không cần insulin tiêm insulin rồi lại tiêm inulin", "không cần gì tiêm insulin rồi lại tiêm insulin"]
    assert ballots(text, hyps) == [("inulin", 0, 0, 1), ("inulin", 1, 1, 1)]
    assert ballots("không có gì", hyps) == []


def test_two_votes_decide_and_otherwise_the_same_video():
    rows = [
        ("a", "v1", "inulin", 0, 0, 4),
        ("b", "v1", "inulin", 0, 0, 2),
        ("c", "v1", "inulin", 0, 0, 0),  # nobody heard either word: the video speaks of insulin
        ("d", "v2", "inulin", 0, 3, 0),
        ("e", "v2", "inulin", 0, 2, 1),
        ("f", "v2", "inulin", 0, 1, 1),  # one model hears the other word, against the video
        ("k", "v2", "inulin", 0, 1, 0),
        ("g", "v3", "inulin", 0, 0, 1),
        ("h", "v4", "inulin", 0, 0, 3),  # clear by itself, but the video speaks of both
        ("i", "v4", "inulin", 0, 3, 0),
        ("j", "v4", "inulin", 0, 0, 0),
        ("l", "v1", "inulin", 0, 1, 0),  # "bệnh homocystin niệu": one vote for the label is not overruled by the video
    ]
    what = {i: c for i, _, _, c in decide(rows)}
    assert what == dict(
        a="swap",
        b="swap",
        c="swap",
        d="keep",
        e="keep",
        f="unclear",
        k="keep",
        g="unclear",
        h="unclear",
        i="keep",
        j="unclear",
        l="unclear",
    )


def test_only_the_named_place_changes():
    text = "Inulin là chất xơ, còn tiêm inulin, Lactate thì khác."
    assert swap(text, [("inulin", 1), ("lactat", 0)]) == "Inulin là chất xơ, còn tiêm insulin, Lactase thì khác."
    assert swap("Inulin!", [("inulin", 0)]) == "Insulin!"
    with pytest.raises(ValueError):
        swap("inulin", [("inulin", 1)])


def test_misspelt_names_are_written_as_usual_and_accepted_spellings_stay():
    assert respell("Colagen, enzim, ADN và nicotin 5 gam") == "Collagen, enzyme, ADN và nicotin 5 gam"


@pytest.mark.parametrize(
    "a, b",
    [
        ("colagen", "collagen"),
        ("enzim enzym", "enzyme enzyme"),
        ("Nicotin", "nicotine"),
        ("tỉ lệ axit", "tỷ lệ acid"),
        ("5 gam", "5 gram"),
    ],
)
def test_two_spellings_of_one_name_are_equal(a, b):
    assert normalize(a) == normalize(b)
    assert normalize(normalize(a)) == normalize(a)


def test_different_substances_stay_different():
    for a, b in (("insulin", "inulin"), ("cortisol", "cortison"), ("lactase", "lactate"), ("glucose", "glucagon")):
        assert normalize(a) != normalize(b)
        assert score_row(f"dùng {a} nhé", f"dùng {b} nhé", a)["terms_right"] == 0


def test_two_files_of_the_same_name_are_refused(tmp_path):
    from compare import score

    refs = {"x": {"text": "a b", "published": "a b", "terms": "", "published_terms": "", "video": "v"}}
    with pytest.raises(SystemExit, match="same name"):
        score(refs, {"x": 0}, [tmp_path / "a/q4.jsonl", tmp_path / "b/q4.jsonl"], "video")


def test_a_list_with_a_label_of_before_the_correction_is_found():
    from make_lists import is_corrected

    assert is_corrected("Tiêm insulin, uống collagen", "Tiêm insulin, uống colagen mỗi ngày.")
    assert not is_corrected("Tiêm inulin, uống collagen", "Tiêm insulin, uống colagen mỗi ngày.")
    assert not is_corrected("Tiêm insulin, uống colagen", "Tiêm insulin, uống colagen mỗi ngày.")
    assert not is_corrected("", "Tiêm insulin")


@pytest.mark.parametrize(
    ("ours", "safe"),
    [
        ("tiêm insulin và vaccine", True),
        ("tiêm inulin và vaccine", False),  # another substance
        ("tiêm gì đó và vaccine", False),  # not heard at all
        ("tiêm insulin và gì đó", False),  # another medical name is lost
    ],
)
def test_a_model_that_confuses_or_loses_names_is_not_safe(ours, safe):
    from substances import count, judge

    refs = {str(i): "tiêm insulin và vaccine" for i in range(5)}
    base = count(refs, refs, {"vaccin"})
    out = judge(count(refs, dict.fromkeys(refs, ours), {"vaccin"}), base)
    assert out["safe"] is safe
    assert judge(base, base)["safe"]
