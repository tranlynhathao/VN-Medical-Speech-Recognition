import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "jobs"))
from transcribe import fitting  # noqa: E402


def small_gpu(room):
    def run(paths):
        if len(paths) > room:
            raise torch.cuda.OutOfMemoryError
        return [p.upper() for p in paths]

    return run


def test_a_batch_that_does_not_fit_shrinks_and_keeps_its_order():
    assert fitting(small_gpu(9), list("abcdefghij"), 32) == (list("ABCDE"), 5)
    assert fitting(small_gpu(9), list("abc"), 5) == (list("ABC"), 5)


def test_one_clip_that_does_not_fit_is_an_error():
    with pytest.raises(torch.cuda.OutOfMemoryError):
        fitting(small_gpu(0), ["a", "b"], 2)
