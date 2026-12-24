"""A blend lies between the two models, and tied weights are moved once."""

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "jobs"))
from blend import blend  # noqa: E402


class Tied(torch.nn.Module):
    def __init__(self, value: float):
        super().__init__()
        self.words, self.out = torch.nn.Embedding(3, 2), torch.nn.Linear(2, 3, bias=False)
        self.words.weight.data.fill_(value)
        self.out.weight = self.words.weight
        self.register_buffer("count", torch.tensor(7))


@pytest.mark.parametrize(("share", "wanted"), [(0.0, 1.0), (0.5, 2.0), (1.0, 3.0)])
def test_the_blend_is_between_the_two(share, wanted):
    base, tuned = Tied(1.0), Tied(3.0)
    blend(base, tuned, share)
    assert torch.all(tuned.words.weight == wanted) and tuned.out.weight is tuned.words.weight
    assert torch.all(base.words.weight == 1.0) and tuned.count == 7


def test_another_model_is_refused():
    with pytest.raises(SystemExit):
        blend(Tied(1.0), torch.nn.Linear(2, 3), 0.5)
