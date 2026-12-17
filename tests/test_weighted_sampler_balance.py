"""WeightedDatasetSampler(costs=...): same epoch clips as the plain split, similar work per micro-batch."""
import numpy as np
import pytest

from wilddet3d.training.weighted_sampler import WeightedDatasetSampler

NAMES = ['a'] * 300 + ['b'] * 50 + ['c'] * 7
WEIGHTS = dict(a=0.5, b=0.3, c=0.2)
COSTS = np.r_[np.full(300, 2.0), np.full(50, 17.0), np.full(7, 9.0)] + np.arange(357) % 3


def samplers(world=8, costs=COSTS, batch=1, epoch=0, n=2000):
    out = [WeightedDatasetSampler(NAMES, WEIGHTS, n, world, r, seed=5, costs=costs, batch_size=batch)
           for r in range(world)]
    for s in out:
        s.set_epoch(epoch)
    return out


def test_plain_split_unchanged():
    s = samplers(costs=None)
    full = s[0].epoch_indices()
    for r, x in enumerate(s):
        assert list(x) == full[r::8].tolist()


@pytest.mark.parametrize('batch', [1, 2])
@pytest.mark.parametrize('epoch', [0, 3])
def test_same_clips_equal_lengths_and_ranks_agree(batch, epoch):
    s = samplers(batch=batch, epoch=epoch)
    rows = [list(x) for x in s]
    assert all(len(r) == s[0].num_samples for r in rows)
    assert sorted(i for r in rows for i in r) == sorted(s[0].epoch_indices()[:8 * s[0].num_samples].tolist())
    assert all((x.rank_indices() == s[0].rank_indices()).all() for x in s)      # every rank derives the same split


def test_micro_batches_are_balanced():
    def ratio(costs):
        rows = np.stack([list(x) for x in samplers(costs=costs)])
        c = COSTS[rows]                       # [world, micro-batches]
        return (c.max(0) / c.mean(0)).mean()
    assert ratio(None) > 1.8 and ratio(COSTS) < 1.05


def test_cost_length_must_match():
    with pytest.raises(ValueError, match='one cost per video'):
        WeightedDatasetSampler(NAMES, WEIGHTS, 100, 4, 0, costs=[1.0])
