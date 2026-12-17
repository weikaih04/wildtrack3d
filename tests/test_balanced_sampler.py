"""Rank-balanced sampler: exact once-per-epoch coverage, shared steps, reduced cost spread."""
import numpy as np

from wilddet3d.training.balanced_sampler import BalancedDistributedSampler, manifest_cost


def ranks(costs, world, epoch=0, seed=3):
    out = []
    for r in range(world):
        s = BalancedDistributedSampler(costs, world, r, seed=seed); s.set_epoch(epoch)
        out.append(list(s))
    return out


def test_each_index_at_most_once_and_equal_lengths():
    costs = np.random.default_rng(0).integers(1, 17, 1003).astype(float)
    per_rank = ranks(costs, 7)
    flat = [i for r in per_rank for i in r]
    assert len(set(flat)) == len(flat) == 7 * (1003 // 7)
    assert len({len(r) for r in per_rank}) == 1 and len(per_rank[0]) == len(BalancedDistributedSampler(costs, 7, 0))


def test_step_spread_is_smaller_than_random_and_epochs_differ():
    costs = np.random.default_rng(1).integers(1, 17, 7000).astype(float)
    per_rank = np.array(ranks(costs, 7))
    spread = (costs[per_rank].max(0) - costs[per_rank].min(0)).mean()
    rng = np.random.default_rng(2); random = rng.permutation(7000)[:6993].reshape(-1, 7)
    assert spread < 0.2 * (costs[random].max(1) - costs[random].min(1)).mean()
    assert ranks(costs, 7, epoch=0)[0] != ranks(costs, 7, epoch=1)[0]


def test_manifest_cost_is_bounded_objects_per_frame():
    assert manifest_cost(dict(frames=100, records=250)) == 2.5
    assert manifest_cost(dict(frames=10, records=500), max_objects=16) == 16
