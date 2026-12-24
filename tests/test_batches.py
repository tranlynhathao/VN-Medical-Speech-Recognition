import torch

from medasr.batches import make_batches, mask_features, rate_factor


def test_every_clip_is_used_once_and_batches_stay_small():
    seconds = [3 + i % 11 for i in range(200)]
    batches = make_batches(seconds, 60, seed=1, epoch=0)
    assert sorted(i for b in batches for i in b) == list(range(200))
    assert all(len(b) * max(seconds[i] for i in b) <= 60 for b in batches)


def test_batches_repeat_for_a_seed_and_change_with_the_epoch():
    seconds = [3 + i % 11 for i in range(200)]
    assert make_batches(seconds, 60, 1, 2) == make_batches(seconds, 60, 1, 2)
    assert make_batches(seconds, 60, 1, 2) != make_batches(seconds, 60, 1, 3)


def test_a_clip_longer_than_a_batch_still_gets_one():
    assert sorted(map(len, make_batches([90, 5, 5], 60, 0, 0))) == [1, 2]


def test_masking_leaves_the_padding_and_most_of_the_clip():
    x = torch.randn(2, 400, 128) + 3
    x[1, 100:] = 0
    y = mask_features(x, torch.tensor([400, 100]), torch.Generator().manual_seed(0))
    assert torch.equal(y[1, 100:], x[1, 100:])
    assert 0.02 < (y != x).float().mean() < 0.6
    assert not torch.equal(x, y) and x[1, 100:].abs().sum() == 0


def test_learning_rate_rises_then_falls_to_zero():
    f = [rate_factor(s, 100, 10) for s in range(101)]
    assert f[0] == 0.1 and max(f) == 1.0 and f.index(1.0) == 9
    assert f[10:] == sorted(f[10:], reverse=True) and f[100] < 1e-9
