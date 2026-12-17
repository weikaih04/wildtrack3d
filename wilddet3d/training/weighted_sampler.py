"""Distributed sampler with fixed per-dataset shares of every epoch (video co-training mixtures).

Each epoch draws ``num_samples`` clip indices: ``round(num_samples * weight)`` from every dataset,
taking that dataset's videos in a fresh random order and cycling through them when the share is
larger than the dataset (a repeated video gets a different clip: the mixed loader keys clip
randomness by occurrence). The epoch list is shuffled and rank ``r`` reads positions ``r::world``.

``costs`` (per-video work estimate) balances the ranks without changing the epoch's clips: the video
losses all-reduce target counts in every forward, so every micro-batch waits for its slowest rank, and a
plain ``r::world`` split mixes 16-object CA-1M / ADT / Waymo clips with 1-object DROID / HOI4D clips in the
same micro-batch (slowest rank ~2.4x the mean work, s2_alldata mixture). The epoch list is cut into blocks
of ``world * batch_size * block_steps`` clips, each block sorted by cost and cut into consecutive
micro-batches (snake order over ranks inside a micro-batch), and the micro-batch order is shuffled.
"""
from __future__ import annotations

import numpy as np
from torch.utils.data import Sampler


def epoch_size(names, weights, base):
    """Samples per epoch such that dataset ``base`` is seen once: len(base) / weight(base)."""
    count = sum(1 for n in names if n == base)
    if not count or weights.get(base, 0) <= 0:
        raise ValueError(f'epoch base dataset {base!r} has no videos or no weight')
    return int(round(count / weights[base]))


class WeightedDatasetSampler(Sampler):
    def __init__(self, names, weights, num_samples, num_replicas, rank, *, seed=0, costs=None, batch_size=1,
                 block_steps=64):
        self.names = list(names)
        total = float(sum(weights.values()))
        self.weights = {k: float(v) / total for k, v in weights.items() if v > 0}
        missing = sorted(set(self.weights) - set(self.names))
        unweighted = sorted(set(self.names) - set(self.weights))
        if missing or unweighted:
            raise ValueError(f'dataset weights {missing} have no videos; videos of {unweighted} have no weight')
        self.pools = {k: np.flatnonzero(np.array(self.names) == k) for k in self.weights}
        self.num_replicas, self.rank, self.seed, self.epoch = int(num_replicas), int(rank), int(seed), 0
        self.num_samples = int(num_samples) // self.num_replicas          # per rank
        if self.num_samples < 1:
            raise ValueError('epoch smaller than one sample per rank')
        self.costs = None if costs is None else np.asarray(costs, np.float64)
        if self.costs is not None and len(self.costs) != len(self.names):
            raise ValueError('one cost per video')
        self.batch_size, self.block_steps = int(batch_size), int(block_steps)

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def epoch_indices(self):
        rng = np.random.default_rng([self.seed, self.epoch])
        total = self.num_samples * self.num_replicas
        keys = sorted(self.weights)
        counts = {k: int(round(total * self.weights[k])) for k in keys}
        counts[keys[int(np.argmax([self.weights[k] for k in keys]))]] += total - sum(counts.values())
        out = []
        for k in keys:
            pool = self.pools[k]
            if counts[k] <= 0:            # a share that rounds to no clip this epoch (very small epochs)
                continue
            reps = -(-counts[k] // len(pool))
            out.append(np.concatenate([rng.permutation(pool) for _ in range(reps)])[:counts[k]])
        out = np.concatenate(out)
        rng.shuffle(out)
        return out

    def rank_indices(self):
        """[world, num_samples] clip indices: row r is rank r's sequence."""
        out, W = self.epoch_indices(), self.num_replicas
        if self.costs is None:
            return out.reshape(-1, W).T
        rng = np.random.default_rng([self.seed, self.epoch, 1])
        step = W * self.batch_size
        n = len(out) // step * step
        snake = np.array([r if (j // W) % 2 == 0 else W - 1 - r for j in range(step) for r in [j % W]])
        micro = []
        for start in range(0, n, step * self.block_steps):
            block = out[start:start + step * self.block_steps]
            block = block[np.argsort(self.costs[block], kind='stable')]
            micro += [block[i:i + step] for i in range(0, len(block), step)]
        order = rng.permutation(len(micro))
        rows = [[] for _ in range(W)]
        for m in order:
            perm = rng.permutation(W)                       # no rank always gets the heaviest clip
            for j, index in enumerate(micro[m]):
                rows[perm[snake[j]]].append(index)
        rest = out[n:]                                      # < one micro-batch: plain split, keeps every clip
        for j, index in enumerate(rest[:len(rest) // W * W]):
            rows[j % W].append(index)
        return np.array(rows)

    def __iter__(self):
        return iter(self.rank_indices()[self.rank].tolist())

    def __len__(self):
        return self.num_samples
