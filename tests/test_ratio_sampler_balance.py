"""Rank-balanced DatasetRatioSampler: same draws per global batch, near-equal prompts per rank."""
import numpy as np
import pytest
from torch.utils.data import ConcatDataset, Dataset

import wilddet3d.data.samplers as samplers
from wilddet3d.data.samplers import DatasetRatioSampler, balanced_rank_groups, estimated_prompts


class Stats(Dataset):
    def __init__(self, stats):
        self.stats = stats

    def __len__(self):
        return len(self.stats)

    def __getitem__(self, i):
        return i

    def prompt_stats(self, i):
        return self.stats[i]


def make_dataset(n=4000, seed=0):
    rng = np.random.default_rng(seed)
    a = Stats([(int(c), 50) for c in rng.integers(0, 14, n)])        # Omni3D-like vocabulary: negatives
    b = Stats([(int(c), int(c)) for c in rng.integers(1, 6, n // 2)])   # per-image vocabulary: none
    return ConcatDataset([a, ConcatDataset([b])])


def test_estimated_prompts_matches_collator_rule():
    ds = ConcatDataset([Stats([(0, 50), (3, 50), (12, 50), (3, 3), (4, 200), (48, 50)])])
    assert [estimated_prompts(ds, i) for i in range(6)] == [0, 6 + 5, 20 + 5, 6, 8, 20 + 2]
    assert estimated_prompts(ConcatDataset([[1, 2]]), 0) is None


def test_balanced_groups_partition_and_balance():
    rng = np.random.default_rng(0)
    for _ in range(50):
        costs = rng.integers(0, 26, 32).astype(float)
        groups = balanced_rank_groups(costs, 8, rng)
        assert groups.shape == (8, 4) and sorted(groups.ravel()) == list(range(32))
        sums = costs[groups].sum(1)
        assert sums.max() - sums.min() <= costs.max()
        assert sums.max() <= costs.reshape(4, 8).sum(0).max()


def sampler_streams(ds, world, per_rank, balance, epoch=0, monkeypatch=None):
    streams = []
    for r in range(world):
        monkeypatch.setattr(samplers, 'get_world_size', lambda: world)
        monkeypatch.setattr(samplers, 'get_rank', lambda r=r: r)
        s = DatasetRatioSampler(ds, target_proportions=[0.6, 0.4], num_samples=world * per_rank * 50,
                                balance_samples_per_rank=per_rank if balance else None)
        s.set_epoch(epoch)
        streams.append(list(s))
    return streams, s


@pytest.mark.parametrize('world,per_rank', [(8, 4), (4, 2)])
def test_balancing_keeps_global_batches_and_lowers_max(world, per_rank, monkeypatch):
    ds = make_dataset()
    plain, _ = sampler_streams(ds, world, per_rank, False, monkeypatch=monkeypatch)
    bal, sampler = sampler_streams(ds, world, per_rank, True, monkeypatch=monkeypatch)
    assert {len(x) for x in bal} == {len(plain[0])}
    cost = lambda i: estimated_prompts(ds, i)
    worst_plain, worst_bal = [], []
    for step in range(len(plain[0]) // per_rank):
        sl = slice(step * per_rank, (step + 1) * per_rank)
        # Same multiset of samples in every global batch; only the rank assignment changes.
        assert sorted(i for x in plain for i in x[sl]) == sorted(i for x in bal for i in x[sl])
        worst_plain.append(max(sum(map(cost, x[sl])) for x in plain))
        worst_bal.append(max(sum(map(cost, x[sl])) for x in bal))
    assert np.mean(worst_bal) < 0.85 * np.mean(worst_plain)
    assert sampler.balance_stats['max_rank_prompts_balanced'] == pytest.approx(np.mean(worst_bal))
    assert sampler.balance_stats['max_rank_prompts_random'] == pytest.approx(np.mean(worst_plain))


def test_balancing_is_deterministic_and_epoch_dependent(monkeypatch):
    ds = make_dataset()
    a, _ = sampler_streams(ds, 4, 2, True, monkeypatch=monkeypatch)
    b, _ = sampler_streams(ds, 4, 2, True, monkeypatch=monkeypatch)
    c, _ = sampler_streams(ds, 4, 2, True, epoch=1, monkeypatch=monkeypatch)
    assert a == b and a != c


def test_mid_epoch_resume_continues_the_interrupted_stream(monkeypatch):
    ds = make_dataset()
    monkeypatch.setattr(samplers, 'get_world_size', lambda: 4)
    monkeypatch.setattr(samplers, 'get_rank', lambda: 2)
    kw = dict(target_proportions=[0.6, 0.4], num_samples=4 * 2 * 50, balance_samples_per_rank=2,
              samples_per_rank_batch=2)
    full = DatasetRatioSampler(ds, **kw)
    full.set_epoch(3)
    reference = list(full)
    monkeypatch.setenv(samplers.RESUME_ENV, '3:7')
    resumed = DatasetRatioSampler(ds, **kw)       # Lightning iterates before set_epoch on resume
    assert list(resumed) == reference[14:]
    resumed.set_epoch(4)
    full.set_epoch(4)
    assert list(resumed) == list(full) and len(resumed) == len(full)
