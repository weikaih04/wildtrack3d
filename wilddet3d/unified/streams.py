"""Run two independent forward passes (the SAM3.1 ViT and LingBot-Depth) on two CUDA streams.

WildDet3D runs its SAM3 backbone and its geometry backend on separate streams; the two are independent
until the early fusion, so the GPU can overlap them instead of running one after the other.
"""
from __future__ import annotations

import os

import torch

_SIDE = {}


def enabled():
    """UNIFIED_PARALLEL_BACKBONES (1 | 0: run them one after the other)."""
    return os.environ.get('UNIFIED_PARALLEL_BACKBONES', '1') == '1' and torch.cuda.is_available()


def _side_stream(device):
    key = torch.device(device).index
    if key not in _SIDE:
        _SIDE[key] = torch.cuda.Stream(device=device)
    return _SIDE[key]


def _tensors(obj):
    if torch.is_tensor(obj):
        yield obj
    elif isinstance(obj, dict):
        for v in obj.values():
            yield from _tensors(v)
    elif isinstance(obj, (list, tuple)):   # NamedTuple included
        for v in obj:
            yield from _tensors(v)


def run_concurrently(main, side, *, keep=()):
    """``main()`` on the current stream and ``side()`` on a second stream, overlapped on the GPU; returns
    (main(), side()). ``main`` is enqueued first, so a host sync inside ``side`` does not hold it back.
    The current stream waits for the side stream before anything reads the results; the side stream's
    outputs (and the tensors in ``keep``, e.g. losses it stored elsewhere) are recorded on the current
    stream so the caching allocator does not reuse their memory early. Autograd replays each op's
    backward on the stream it ran on and synchronises across streams."""
    if not enabled():
        return main(), side()
    current = torch.cuda.current_stream()
    other = _side_stream(current.device)
    other.wait_stream(current)              # inputs written on the current stream
    a = main()
    with torch.cuda.stream(other):
        b = side()
    current.wait_stream(other)
    for t in _tensors((b, keep() if callable(keep) else keep)):
        if t.is_cuda:
            t.record_stream(current)
    return a, b
