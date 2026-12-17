import collections

import pytest

from wilddet3d.training.weighted_sampler import WeightedDatasetSampler, epoch_size

NAMES = ['sav'] * 100 + ['ca1m'] * 10 + ['adt'] * 2
WEIGHTS = {'sav': 0.6, 'ca1m': 0.3, 'adt': 0.1}


def test_epoch_shares_ranks_and_cycling():
    total = epoch_size(NAMES, WEIGHTS, 'sav')               # sav seen once: 100 / 0.6
    assert total == 167
    samplers = [WeightedDatasetSampler(NAMES, WEIGHTS, total, 4, r, seed=1) for r in range(4)]
    parts = [list(s) for s in samplers]
    assert all(len(p) == len(s) == 41 for p, s in zip(parts, samplers))
    allidx = sum(parts, [])
    counts = collections.Counter(NAMES[i] for i in allidx)
    assert abs(counts['sav'] - 0.6 * 164) <= 1 and abs(counts['ca1m'] - 0.3 * 164) <= 1
    assert abs(counts['adt'] - 0.1 * 164) <= 1                # 2 ADT videos cycled ~8 times each
    sav = [i for i in allidx if NAMES[i] == 'sav']
    assert len(set(sav)) == len(sav)                          # no repeat while a pool lasts
    first = list(samplers[0])
    samplers[0].set_epoch(1)
    assert list(samplers[0]) != first                         # new order every epoch


def test_weights_must_cover_datasets():
    with pytest.raises(ValueError):
        WeightedDatasetSampler(NAMES, {'sav': 1.0}, 50, 1, 0)
    with pytest.raises(ValueError):
        WeightedDatasetSampler(NAMES, {**WEIGHTS, 'waymo': 0.1}, 50, 1, 0)


def test_mixed_loader_accumulation_keeps_one_task_per_optimizer_step():
    from wilddet3d.training.mixed_loader import MixedTaskLoader
    loaders = {'video_3d': [{'task': 'video_3d', 'i': i} for i in range(12)],
               'image_detection': [{'task': 'image_detection', 'i': i} for i in range(4)]}
    mixed = MixedTaskLoader(loaders, {'video_3d': 12, 'image_detection': 4}, seed=3, rank=0, world_size=1,
                            accumulate=4)
    schedule = mixed._schedule
    assert len(schedule) == 16 and schedule.count('image_detection') == 4
    assert all(len(set(schedule[i:i + 4])) == 1 for i in range(0, 16, 4))
    with pytest.raises(ValueError):
        MixedTaskLoader(loaders, {'video_3d': 10, 'image_detection': 4}, rank=0, world_size=1, accumulate=4)
