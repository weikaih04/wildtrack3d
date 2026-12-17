"""Rank-balanced distributed sampling: every global step gives all ranks similar work.

DDP waits for the slowest rank each step. Per-clip cost on the frozen-tracker V2 path
tracks the number of object-frames with 3D targets (measured corr 0.90), so each video
gets a cost proxy ``min(records/frames, max_objects)`` from its manifest row.

Per epoch: a seeded permutation (same on every rank) is cut into blocks of
``world_size * block_steps`` indices; inside a block indices are sorted by cost and
consecutive ``world_size`` indices form one global step; step order is then shuffled.
Every index appears at most once per epoch (the remainder is dropped, like
``DistributedSampler(drop_last=True)``) and rank ``r`` takes position ``r`` of each step.
"""
from __future__ import annotations

import math

import numpy as np
from torch.utils.data import Sampler


def manifest_cost(record, max_objects=16):
    if 'num_tracks' in record and 'records' not in record:   # WT3D-Video index row
        return min(float(record['num_tracks']), float(max_objects))
    frames = max(int(record.get('frames') or 1), 1)
    return min(float(record.get('records') or 0) / frames, float(max_objects))


def clip_cost(record, clip_length, max_objects=16):
    """Work of one training clip of a WT3D-Video index row: frames x (1 + objects); the frame term stands for
    the per-frame backbone / depth work. A whole-video short clip (FoundationPose pairs) has fewer frames."""
    frames = min(int(clip_length), int(record.get('num_frames') or clip_length))
    return frames * (1.0 + manifest_cost(record, max_objects))


class BalancedDistributedSampler(Sampler):
    def __init__(self, costs, num_replicas, rank, *, seed=0, block_steps=64):
        if not 0 <= rank < num_replicas:
            raise ValueError('rank must lie in [0, num_replicas)')
        self.costs = np.asarray(costs, np.float64)
        self.num_replicas, self.rank = int(num_replicas), int(rank)
        self.seed, self.block_steps, self.epoch = int(seed), int(block_steps), 0
        self.num_samples = len(self.costs) // self.num_replicas

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def steps(self):
        """Global step list: each entry holds one index per rank."""
        rng = np.random.default_rng([self.seed, self.epoch])
        order = rng.permutation(len(self.costs))[:self.num_samples * self.num_replicas]
        block = self.num_replicas * self.block_steps
        groups = []
        for start in range(0, len(order), block):
            chunk = order[start:start + block]
            chunk = chunk[np.argsort(self.costs[chunk], kind='stable')]
            groups.extend(chunk[i:i + self.num_replicas] for i in range(0, len(chunk), self.num_replicas))
        rng.shuffle(groups)
        return groups

    def __iter__(self):
        return iter(int(group[self.rank]) for group in self.steps())

    def __len__(self):
        return self.num_samples
