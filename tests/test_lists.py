import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import make_lists  # noqa: E402
from make_lists import draw_videos  # noqa: E402

from medasr.text import is_english  # noqa: E402

ROWS = [(f"train/v{v}-{k}", "5") for v in range(50) for k in range(1 + v % 7)]
VIDEO = {i: i.split("-")[0] for i, _ in ROWS}


def test_whole_videos_are_drawn():
    got = {i for i, _ in draw_videos(ROWS, VIDEO, 0.1, 0)}
    videos = {VIDEO[i] for i in got}
    assert got == {i for i, _ in ROWS if VIDEO[i] in videos}
    assert 0.1 * len(ROWS) <= len(got) < 0.1 * len(ROWS) + 7


def test_the_draw_depends_only_on_the_seed():
    assert draw_videos(ROWS, VIDEO, 0.3, 1) == draw_videos(ROWS, VIDEO, 0.3, 1) != draw_videos(ROWS, VIDEO, 0.3, 2)


def test_only_sentences_without_vietnamese_are_english():
    assert is_english("Carbohydrates can be simple or complex, depending on their structure.")
    assert not is_english("Insulin là hormone do tuyến tụy tiết ra")
    assert not is_english("5 alpha reductase là một enzyme chuyển đổi hóc môn nam testosterone")
    assert not is_english("insulin glucose") and not is_english("")


def test_english_clips_are_repeated_and_nothing_is_lost(tmp_path, monkeypatch):
    rows = ["a\t3.0\tInsulin là hormone do tuyến tụy tiết ra\n", "b\t2.0\tthe cell recognizes its mistake\n"]
    (tmp_path / "in.tsv").write_text("".join(rows), encoding="utf-8")
    monkeypatch.setattr(
        sys, "argv", ["make_lists.py", "repeat-english", str(tmp_path / "in.tsv"), str(tmp_path / "out.tsv"), "4"]
    )
    make_lists.main()
    assert (tmp_path / "out.tsv").read_text(encoding="utf-8").splitlines(True) == [*rows, *[rows[1]] * 3]
