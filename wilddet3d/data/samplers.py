"""Dataset-ratio weighted sampler for multi-dataset training."""

from __future__ import annotations

import bisect
import math
import os
from collections.abc import Callable, Iterator, Sequence

import numpy as np
import torch
from torch.utils.data import ConcatDataset, DataLoader, Sampler
from torch.utils.data.distributed import DistributedSampler

from vis4d.common.distributed import get_rank, get_world_size
from vis4d.data.data_pipe import DataPipe
from vis4d.data.loader import build_train_dataloader
from vis4d.data.typing import DictData, DictDataOrList


def estimated_prompts(dataset, index: int, max_categories: int = 10,
                      max_negatives: int = 5) -> float | None:
    """Prompts WildDet3DCollator builds for one sample, from its annotations only.

    Per present category the collator makes two queries (multi-target + single-target;
    at most `max_categories` categories), plus up to `max_negatives` absent-category text
    queries when the vocabulary has at most 100 names; images without boxes make none.
    Returns None when the leaf dataset has no `prompt_stats`.
    """
    while isinstance(dataset, ConcatDataset):
        part = bisect.bisect_right(dataset.cumulative_sizes, index)
        if part:
            index -= dataset.cumulative_sizes[part - 1]
        dataset = dataset.datasets[part]
    stats = getattr(dataset, "prompt_stats", None)
    if stats is None:
        return None
    categories, vocabulary = stats(index)
    if categories <= 0:
        return 0.0
    negatives = min(max(vocabulary - categories, 0), max_negatives) if 0 < vocabulary <= 100 else 0
    return 2.0 * min(categories, max_categories) + negatives


def balanced_rank_groups(costs: np.ndarray, num_ranks: int, rng: np.random.Generator) -> np.ndarray:
    """Split num_ranks * k items into num_ranks groups of k with near-equal cost sums.

    Largest-first greedy into the lightest non-full group, then pairwise swaps between the
    heaviest and lightest groups while they reduce the maximum. Returns item positions,
    shape [num_ranks, k]; the group-to-rank order is shuffled with `rng`.
    """
    costs = np.asarray(costs, np.float64)
    k = len(costs) // num_ranks
    assert k * num_ranks == len(costs)
    groups = [[] for _ in range(num_ranks)]
    sums = np.zeros(num_ranks)
    for item in np.argsort(-costs, kind="stable"):
        open_groups = [g for g in range(num_ranks) if len(groups[g]) < k]
        g = min(open_groups, key=lambda x: sums[x])
        groups[g].append(int(item))
        sums[g] += costs[item]
    for _ in range(4 * num_ranks * k):
        hi, lo = int(np.argmax(sums)), int(np.argmin(sums))
        gap = sums[hi] - sums[lo]
        best = None
        for a in range(k):
            for b in range(k):
                d = costs[groups[hi][a]] - costs[groups[lo][b]]
                if 0 < d < gap and (best is None or abs(gap - 2 * d) < abs(gap - 2 * best[2])):
                    best = (a, b, d)
        if best is None:
            break
        a, b, d = best
        groups[hi][a], groups[lo][b] = groups[lo][b], groups[hi][a]
        sums[hi] -= d
        sums[lo] += d
    out = np.array(groups, np.int64)
    return out[rng.permutation(num_ranks)]


RESUME_ENV = "WILDDET3D_RESUME_SAMPLER"


def resume_position_from_checkpoint(path: str) -> tuple[int, int]:
    """(epoch, batches already trained in it) from a Lightning checkpoint's loop state."""
    ckpt = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
    loop = ckpt["loops"]["fit_loop"]
    batches = loop["epoch_loop.batch_progress"]["current"]
    # Step checkpoints are written in on_train_batch_end: the batch was fetched and
    # processed, `completed` is incremented on restore.
    if batches["ready"] - batches["completed"] > 1:
        raise ValueError(f"unexpected batch progress in {path}: {batches}")
    ready = int(batches["ready"])
    if os.environ.get("WILDTRACK_APPROX_RESUME") == "1":
        # Other accumulation than the checkpoint's (approximate resume, wilddet3d/training/callbacks.py): the same
        # number of optimizer steps, in this run's micro-batches.
        old = int(ckpt.get("wildtrack_training", {}).get("metadata", {}).get("accumulate", 1))
        new = int(os.environ.get("UNIFIED_ACCUMULATE", old))
        if ready % old:
            raise ValueError(f"approximate resume: {ready} micro-batches is not a whole number of accumulation windows ({old})")
        ready = ready // old * new
    return int(loop["epoch_progress"]["current"]["processed"]), ready


class DatasetRatioSampler(Sampler[int]):
    """Weighted sampler that controls per-dataset sampling ratios.

    For a ConcatDataset with N sub-datasets, this sampler assigns each
    sample a weight based on which sub-dataset it belongs to, then
    performs weighted random sampling. This allows controlling the
    proportion each dataset appears during training without dropping
    any data.

    Two modes of specifying ratios:

    1. dataset_ratios (original): raw per-dataset weights.
       weight_i = ratio_i / size_i, proportion is derived.
       Example: dataset_ratios=[1.0, 1.0] for Omni3D(100K)+CA-1M(200K)
       -> 50/50 sampling proportion.

    2. target_proportions (new): directly specify desired proportions.
       Must sum to 1.0. Weights are computed automatically.
       Example: target_proportions=[0.5, 0.25, 0.25]
       -> Omni3D 50%, CA-1M 25%, Waymo 25%.

    epoch_dataset_idx: If set, one epoch = the specified dataset sees
    every sample once. num_samples is computed as:
        size[idx] / proportion[idx]

    Supports distributed training (splits indices across ranks).

    Args:
        dataset: A ConcatDataset (e.g., DataPipe with multiple datasets).
        dataset_ratios: Per-dataset sampling weight. Mutually exclusive
            with target_proportions.
        target_proportions: Per-dataset target proportion (must sum to 1).
            Mutually exclusive with dataset_ratios.
        epoch_dataset_idx: If set, one epoch = this dataset sees all its
            samples once. Overrides num_samples.
        num_samples: Total samples per epoch. If None and
            epoch_dataset_idx is None, uses sum of all dataset sizes.
        shuffle: Whether to shuffle indices each epoch.
        seed: Random seed for reproducibility.
        balance_samples_per_rank: If set (the per-rank batch size), every global
            batch (the same random draws as without balancing) is re-split across
            ranks so each rank's estimated prompt count (`estimated_prompts`) is
            near-equal. DDP waits for the slowest rank, and the per-rank step time
            is linear in the prompt count.
        samples_per_rank_batch: Per-rank batch size, used to resume mid-epoch.

    Mid-epoch resume: Lightning creates the train iterator before `set_epoch` and
    replays a non-stateful loader from the epoch start. If `WILDDET3D_RESUME_SAMPLER`
    is "epoch:batches" (set by tools/train_video.py --resume), the first iteration
    uses that epoch and skips its first `batches` per-rank batches, so a resumed run
    sees exactly the samples the uninterrupted run would have.
    """

    def __init__(
        self,
        dataset: ConcatDataset,
        dataset_ratios: list[float] | None = None,
        target_proportions: list[float] | None = None,
        epoch_dataset_idx: int | None = None,
        num_samples: int | None = None,
        shuffle: bool = True,
        seed: int = 0,
        balance_samples_per_rank: int | None = None,
        samples_per_rank_batch: int = 1,
    ) -> None:
        """Creates an instance of the class."""
        assert isinstance(dataset, ConcatDataset), (
            "dataset must be a ConcatDataset (e.g., DataPipe)"
        )
        assert (dataset_ratios is None) != (target_proportions is None), (
            "Exactly one of dataset_ratios or target_proportions "
            "must be provided"
        )
        self.dataset = dataset
        self.shuffle = shuffle
        self.seed = seed
        self.epoch = 0

        num_datasets = len(dataset.datasets)
        sizes = [len(d) for d in dataset.datasets]

        if target_proportions is not None:
            assert len(target_proportions) == num_datasets, (
                f"target_proportions length ({len(target_proportions)}) "
                f"must match number of sub-datasets ({num_datasets})"
            )
            assert abs(sum(target_proportions) - 1.0) < 1e-6, (
                f"target_proportions must sum to 1.0, "
                f"got {sum(target_proportions)}"
            )
            # weight per sample = proportion_i / size_i
            # Expected count: num_samples * (prop_i/size_i * size_i) / sum(prop) = num_samples * prop_i
            sample_weights = []
            for size, prop in zip(sizes, target_proportions):
                w = prop / size
                sample_weights.extend([w] * size)
            proportions = list(target_proportions)
        else:
            assert len(dataset_ratios) == num_datasets, (
                f"dataset_ratios length ({len(dataset_ratios)}) must "
                f"match number of sub-datasets ({num_datasets})"
            )
            # weight_i = ratio_i / size_i
            sample_weights = []
            for size, ratio in zip(sizes, dataset_ratios):
                w = ratio / size
                sample_weights.extend([w] * size)
            # Compute actual proportions for epoch_dataset_idx
            raw = [r / s for r, s in zip(dataset_ratios, sizes)]
            total = sum(raw)
            proportions = [r / total for r in raw]

        self.weights = torch.tensor(sample_weights, dtype=torch.float64)

        # Determine num_samples (epoch length)
        if epoch_dataset_idx is not None:
            assert 0 <= epoch_dataset_idx < num_datasets
            # 1 epoch = dataset[idx] sees all samples once
            self.num_samples = int(
                sizes[epoch_dataset_idx] / proportions[epoch_dataset_idx]
            )
            print(
                f"[DatasetRatioSampler] epoch_dataset_idx={epoch_dataset_idx}"
                f" ({sizes[epoch_dataset_idx]} samples,"
                f" {proportions[epoch_dataset_idx]:.1%} proportion)"
                f" -> {self.num_samples} samples/epoch"
            )
        elif num_samples is not None:
            self.num_samples = num_samples
        else:
            self.num_samples = len(dataset)

        # Log dataset info
        for i, (size, prop) in enumerate(zip(sizes, proportions)):
            expected = int(self.num_samples * prop)
            print(
                f"[DatasetRatioSampler] dataset[{i}]: "
                f"size={size}, proportion={prop:.1%}, "
                f"~{expected} samples/epoch"
            )

        # Distributed settings
        self.world_size = get_world_size()
        self.rank = get_rank()
        # Each rank gets an equal share
        self.num_samples_per_rank = math.ceil(
            self.num_samples / self.world_size
        )
        self.total_size = self.num_samples_per_rank * self.world_size

        self.balance_samples_per_rank = balance_samples_per_rank
        self.samples_per_rank_batch = int(samples_per_rank_batch)
        self._resume = None
        if os.environ.get(RESUME_ENV):
            epoch, batches = (int(x) for x in os.environ[RESUME_ENV].split(":"))
            if 0 < batches * self.samples_per_rank_batch < self.num_samples_per_rank:
                self._resume = (epoch, batches)
        self._costs = None
        self.balance_stats: dict[str, float] = {}

    def _cost(self, indices: np.ndarray) -> np.ndarray:
        if self._costs is None:
            self._costs = np.full(len(self.dataset), np.nan, np.float32)
        missing = np.unique(indices[np.isnan(self._costs[indices])])
        for i in missing:
            cost = estimated_prompts(self.dataset, int(i))
            self._costs[i] = 0.0 if cost is None else cost
        return self._costs[indices].astype(np.float64)

    def _balance(self, indices: list[int]) -> list[int]:
        """Re-split each global batch across ranks (rank r reads positions r::world)."""
        per_rank, world = self.balance_samples_per_rank, self.world_size
        block = per_rank * world
        order = np.asarray(indices, np.int64)
        costs = self._cost(order)
        rng = np.random.default_rng([self.seed, self.epoch, 7])
        before, after = [], []
        for start in range(0, len(order) - block + 1, block):
            chunk, cost = order[start:start + block], costs[start:start + block]
            groups = balanced_rank_groups(cost, world, rng)     # [world, per_rank] positions
            before.append(cost.reshape(per_rank, world).sum(0).max())
            after.append(cost[groups].sum(1).max())
            order[start:start + block] = chunk[groups.T.reshape(-1)]
        if before:
            mean = costs[: len(before) * block].sum() / (len(before) * world)
            self.balance_stats = dict(mean_rank_prompts=float(mean),
                                      max_rank_prompts_random=float(np.mean(before)),
                                      max_rank_prompts_balanced=float(np.mean(after)))
        return order.tolist()

    def __iter__(self) -> Iterator[int]:
        """Generate sampled indices."""
        skip = 0
        if self._resume is not None:
            self.epoch, batches = self._resume
            self._resume = None
            skip = batches * self.samples_per_rank_batch
            print(f"[DatasetRatioSampler] resuming epoch {self.epoch} after {batches} batches", flush=True)
        g = torch.Generator()
        g.manual_seed(self.seed + self.epoch)

        indices = torch.multinomial(
            self.weights,
            num_samples=self.total_size,
            replacement=True,
            generator=g,
        ).tolist()

        if self.balance_samples_per_rank and self.world_size > 1:
            indices = self._balance(indices)
            if self.rank == 0 and self.balance_stats:
                print(f"[DatasetRatioSampler] epoch {self.epoch} rank balance: {self.balance_stats}",
                      flush=True)

        # Subsample for this rank
        indices = indices[self.rank::self.world_size]
        assert len(indices) == self.num_samples_per_rank

        return iter(indices[skip:])

    def __len__(self) -> int:
        """Return number of samples for this rank."""
        return self.num_samples_per_rank

    def set_epoch(self, epoch: int) -> None:
        """Set epoch for shuffling (required for distributed training)."""
        self.epoch = epoch


def build_train_dataloader_with_ratios(
    dataset: DataPipe,
    dataset_ratios: list[float] | None = None,
    target_proportions: list[float] | None = None,
    epoch_dataset_idx: int | None = None,
    num_samples: int | None = None,
    balance_ranks: bool = False,
    **kwargs,
) -> DataLoader[DictDataOrList]:
    """Build training dataloader with per-dataset ratio sampling.

    Thin wrapper around vis4d's build_train_dataloader that creates a
    DatasetRatioSampler at runtime (when the dataset is instantiated).

    Two ways to specify dataset mixing:

    1. dataset_ratios: raw weights (original, for backwards compat).
       Example: dataset_ratios=[1.0, 1.0] -> equal weight per dataset.

    2. target_proportions: direct proportions (must sum to 1.0).
       Example: target_proportions=[0.5, 0.25, 0.25]

    Args:
        dataset: DataPipe (ConcatDataset) with multiple sub-datasets.
        dataset_ratios: Per-dataset sampling weight (mutually exclusive
            with target_proportions).
        target_proportions: Per-dataset target proportion, must sum to 1.
        epoch_dataset_idx: If set, 1 epoch = this dataset sees all its
            samples once. Overrides num_samples.
        num_samples: Total samples per epoch (overridden by
            epoch_dataset_idx).
        balance_ranks: Balance estimated prompts across ranks within each
            global batch (see DatasetRatioSampler.balance_samples_per_rank).
        **kwargs: All other arguments forwarded to build_train_dataloader.
    """
    sampler = DatasetRatioSampler(
        dataset,
        dataset_ratios=dataset_ratios,
        target_proportions=target_proportions,
        epoch_dataset_idx=epoch_dataset_idx,
        num_samples=num_samples,
        shuffle=kwargs.pop("shuffle", True),
        balance_samples_per_rank=kwargs["samples_per_gpu"] if balance_ranks else None,
        samples_per_rank_batch=kwargs.get("samples_per_gpu", 1),
    )
    # shuffle must be False when using custom sampler (PyTorch requirement)
    return build_train_dataloader(
        dataset=dataset, sampler=sampler, shuffle=False, **kwargs
    )
