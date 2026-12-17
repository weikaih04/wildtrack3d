"""Deterministic task budgets and consumed-position resume without video replay.

The mixed path wraps map-style PyTorch loaders. Dataset *and collator* randomness
is keyed by sample occurrence, so worker prefetch does not change augmentation
after a restart. Legacy image-only loaders are unaffected. Runtime model state
belongs to each clip, never to this loader.
"""
from __future__ import annotations

from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import inspect
import random

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, IterableDataset, RandomSampler


def _seed(*parts) -> int:
    return int.from_bytes(hashlib.sha256(repr(parts).encode()).digest()[:8], "little") % (2**63 - 1)


@contextmanager
def _sample_rng(seed):
    python_state, numpy_state = random.getstate(), np.random.get_state()
    torch_state = torch.get_rng_state()
    try:
        random.seed(seed)
        np.random.seed(seed % (2**32))
        # CPU-only generator: do not initialize or reseed CUDA inside workers.
        torch.set_rng_state(torch.Generator().manual_seed(seed).get_state())
        yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)
        torch.set_rng_state(torch_state)


@dataclass(frozen=True)
class _Request:
    index: int
    epoch: int
    occurrence: int


@dataclass
class _Item:
    value: object
    request: _Request


class _OccurrenceDataset(Dataset):
    def __init__(self, dataset, seed):
        self.dataset, self.seed = dataset, seed

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, request):
        with _sample_rng(_seed(self.seed, request.epoch, request.occurrence, request.index)):
            if hasattr(self.dataset, "set_epoch"):
                self.dataset.set_epoch(request.epoch)
            index = ((request.index, request.epoch, request.occurrence)
                     if getattr(self.dataset, "accepts_occurrence_index", False)
                     else request.index)
            value = self.dataset[index]
        return _Item(value, request)


class _OccurrenceCollate:
    def __init__(self, collate, seed):
        self.collate, self.seed = collate, seed

    def __call__(self, items):
        signature = [(x.request.epoch, x.request.occurrence, x.request.index) for x in items]
        with _sample_rng(_seed(self.seed, "collate", signature)):
            return self.collate([x.value for x in items])


class _ReplayBatchSampler:
    """Skip old indices, not old decoded samples; each request has a stable seed."""
    def __init__(self, batch_sampler, seed):
        self.base, self.seed = batch_sampler, seed
        self.sampler = batch_sampler.sampler
        self.epoch, self.start_batch = 0, 0

    def set_epoch(self, epoch):
        self.epoch = epoch
        if hasattr(self.sampler, "set_epoch"):
            self.sampler.set_epoch(epoch)

    def __iter__(self):
        # RandomSampler without an explicit generator otherwise consumes model RNG.
        if isinstance(self.sampler, RandomSampler):
            self.sampler.generator = torch.Generator().manual_seed(_seed(self.seed, self.epoch))
        occurrence = 0
        for batch_index, indices in enumerate(self.base):
            requests = [_Request(int(index), self.epoch, occurrence + i)
                        for i, index in enumerate(indices)]
            occurrence += len(requests)
            if batch_index >= self.start_batch:
                yield requests

    def __len__(self):
        return max(0, len(self.base) - self.start_batch)


def _wrap_loader(loader, seed):
    if not isinstance(loader, DataLoader):
        return loader
    if type(loader) is not DataLoader or isinstance(loader.dataset, IterableDataset):
        raise TypeError("Mixed exact resume requires a plain map-style DataLoader")
    if loader.batch_sampler is None:
        raise ValueError("Mixed loaders require batched datasets")
    sampler = _ReplayBatchSampler(loader.batch_sampler, seed)
    kwargs = dict(dataset=_OccurrenceDataset(loader.dataset, seed), batch_sampler=sampler,
                  collate_fn=_OccurrenceCollate(loader.collate_fn, seed),
                  num_workers=loader.num_workers, pin_memory=loader.pin_memory,
                  timeout=loader.timeout, worker_init_fn=loader.worker_init_fn,
                  persistent_workers=loader.persistent_workers,
                  generator=torch.Generator().manual_seed(seed))
    if loader.num_workers:
        kwargs["prefetch_factor"] = loader.prefetch_factor
        kwargs["multiprocessing_context"] = loader.multiprocessing_context
    if loader.pin_memory_device:
        kwargs["pin_memory_device"] = loader.pin_memory_device
    if "in_order" in inspect.signature(DataLoader).parameters:
        kwargs["in_order"] = True
    return DataLoader(**kwargs)


class _EpochProxy:
    def __init__(self, owner):
        self.owner = owner

    def set_epoch(self, epoch):
        self.owner.set_epoch(epoch)


class MixedTaskLoader:
    """One task per global batch. Child samplers must already shard by rank.

    Call ``acknowledge(batch['_schedule'])`` only after training consumed the
    batch. ``state_dict`` records this committed cursor, not iterator/prefetch
    position. Budgets must fit within each child loader; there is no implicit
    cycling/replacement. Generic small iterables replay their consumed prefix;
    production DataLoaders skip only indices through _ReplayBatchSampler.
    """
    STATE_VERSION = 1

    def __init__(self, loaders: Mapping, batch_budgets: Mapping, seed=0,
                 manifest_hash="", rank=None, world_size=None, accumulate=1):
        if set(loaders) != set(batch_budgets) or not loaders:
            raise ValueError("loaders and batch_budgets must have identical nonempty task keys")
        initialized = torch.distributed.is_available() and torch.distributed.is_initialized()
        self.rank = (torch.distributed.get_rank() if initialized else 0) if rank is None else rank
        self.world_size = (torch.distributed.get_world_size() if initialized else 1) if world_size is None else world_size
        if self.world_size < 1 or not 0 <= self.rank < self.world_size:
            raise ValueError("Invalid distributed rank/world size")
        self.seed, self.manifest_hash = int(seed), str(manifest_hash)
        self.batch_budgets = {k: int(v) for k, v in batch_budgets.items()}
        if any(v < 0 or v != batch_budgets[k] for k, v in self.batch_budgets.items()) or not sum(self.batch_budgets.values()):
            raise ValueError("Task budgets must be nonnegative integer batch counts with positive total")
        # Gradient accumulation: the schedule is drawn over optimizer steps and every task entry is repeated
        # ``accumulate`` times, so all micro-batches of one optimizer step share a task (SAM 2: a full batch
        # from one source per iteration). Lightning's accumulate_grad_batches must equal it.
        self.accumulate = int(accumulate)
        if self.accumulate < 1 or any(v % self.accumulate for v in self.batch_budgets.values()):
            raise ValueError("Task budgets must be multiples of the gradient accumulation")
        self.sampling_spec = {}
        for task, loader in loaders.items():
            if self.batch_budgets[task] > len(loader):
                raise ValueError(f"{task} budget exceeds loader length; explicit resampling is required")
            if isinstance(loader, DataLoader):
                sampler = getattr(loader.batch_sampler, "sampler", loader.sampler)
                self.sampling_spec[task] = {
                    "dataset_size": len(loader.dataset), "batches": len(loader),
                    "batch_size": getattr(loader.batch_sampler, "batch_size", None),
                    "drop_last": getattr(loader.batch_sampler, "drop_last", None),
                    "sampler": type(sampler).__module__ + "." + type(sampler).__qualname__,
                    **{key: getattr(sampler, key, None)
                       for key in ("seed", "shuffle", "replacement", "num_samples")},
                }
            else:
                self.sampling_spec[task] = {"batches": len(loader)}
            if isinstance(loader, DataLoader) and self.world_size > 1:
                replicas = getattr(sampler, "num_replicas", getattr(sampler, "world_size", None))
                if replicas != self.world_size or getattr(sampler, "rank", None) != self.rank:
                    raise ValueError(f"{task} loader is not explicitly sharded for this rank/world size")
        self.loaders = {task: _wrap_loader(loader, _seed(self.seed, task, self.rank))
                        for task, loader in loaders.items()}
        self.sampler = _EpochProxy(self)
        self.epoch, self.consumed = 0, 0
        self._iterators = None
        self._yielded = 0
        self._schedule = self._make_schedule()

    def _make_schedule(self):
        steps = [task for task in sorted(self.batch_budgets)
                 for _ in range(self.batch_budgets[task] // self.accumulate)]
        random.Random(_seed(self.seed, self.epoch, "task_schedule")).shuffle(steps)
        return [task for task in steps for _ in range(self.accumulate)]

    def __len__(self):
        # Full epoch length, even after resume; Lightning owns loop progress.
        return sum(self.batch_budgets.values())

    def set_epoch(self, epoch):
        epoch = int(epoch)
        if epoch != self.epoch:
            if self._iterators is not None and self.consumed != len(self):
                raise RuntimeError("Cannot change epoch with uncommitted training batches")
            self.epoch, self.consumed = epoch, 0
            self._schedule = self._make_schedule()
            self._iterators = None
        for loader in self.loaders.values():
            if hasattr(loader, "batch_sampler") and hasattr(loader.batch_sampler, "set_epoch"):
                loader.batch_sampler.set_epoch(epoch)
            elif hasattr(loader, "sampler") and hasattr(loader.sampler, "set_epoch"):
                loader.sampler.set_epoch(epoch)

    def __iter__(self):
        counts = {task: self._schedule[:self.consumed].count(task) for task in self.loaders}
        self._iterators = {}
        for task, loader in self.loaders.items():
            if self.batch_budgets[task] == 0:
                self._iterators[task] = iter(())
                continue
            if isinstance(loader, DataLoader):
                loader.batch_sampler.set_epoch(self.epoch)
                loader.batch_sampler.start_batch = counts[task]
                loader.generator.manual_seed(_seed(self.seed, task, self.rank, self.epoch, "workers"))
                iterator = iter(loader)
            else:
                iterator = iter(loader)
                for _ in range(counts[task]):
                    next(iterator)
            self._iterators[task] = iterator
        self._yielded = self.consumed
        return self

    def __next__(self):
        if self._iterators is None:
            # Lightning can retain this outer iterator while calling set_epoch
            # after an epoch-boundary checkpoint. Rebuild child iterators lazily.
            self.__iter__()
        if self._yielded >= len(self):
            raise StopIteration
        position = self._yielded
        task = self._schedule[position]
        try:
            raw = next(self._iterators[task])
        except StopIteration as exc:
            raise RuntimeError(f"{task} loader exhausted before its declared batch budget") from exc
        if isinstance(raw, Mapping) and "task" in raw:
            if raw["task"] != task:
                raise ValueError("Child batch task disagrees with schedule")
            batch = dict(raw)
        elif task == "image_detection":
            batch = {"task": task, "image_batch": raw}
        else:
            raise ValueError("Video collator must return a task envelope")
        batch["_schedule"] = {"epoch": self.epoch, "position": position, "task": task}
        self._yielded += 1
        return batch

    def acknowledge(self, token):
        if (int(token["epoch"]) != self.epoch or int(token["position"]) != self.consumed
                or self.consumed >= self._yielded or token["task"] != self._schedule[self.consumed]):
            raise ValueError("Batch acknowledgement is stale, out of order, or was not yielded")
        self.consumed += 1

    def state_dict(self):
        return dict(version=self.STATE_VERSION, seed=self.seed, epoch=self.epoch,
                    consumed=self.consumed, batch_budgets=self.batch_budgets.copy(),
                    manifest_hash=self.manifest_hash, world_size=self.world_size,
                    sampling_spec=self.sampling_spec)

    def load_state_dict(self, state, approximate=False):
        """approximate=True (WILDTRACK_APPROX_RESUME=1, set by TrainingStateCallback): the checkpoint comes from another
        world size / accumulation; `consumed` was already rescaled to this loader's micro-batches. The topology-dependent
        fields (world_size, batch_budgets, sampling_spec) are then this loader's own; the data order is not the one the
        original topology would have produced (same seed, different per-rank split)."""
        topology = ("batch_budgets", "sampling_spec", "world_size")
        for key, expected in (("version", self.STATE_VERSION), ("seed", self.seed),
                              ("batch_budgets", self.batch_budgets),
                              ("sampling_spec", self.sampling_spec),
                              ("manifest_hash", self.manifest_hash), ("world_size", self.world_size)):
            if approximate and key in topology:
                continue
            if state.get(key) != expected:
                raise ValueError(f"Exact resume requires matching {key}")
        consumed = int(state["consumed"])
        if not 0 <= consumed <= len(self):
            raise ValueError("Invalid consumed batch cursor")
        self.epoch, self.consumed = int(state["epoch"]), consumed
        self._schedule = self._make_schedule()
        self._iterators = None
