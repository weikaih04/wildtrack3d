"""In-loop video eval work queue (UnifiedVideoEvalCallback.run): every video predicted exactly once across
ranks, claimed longest first, and a re-run redoes videos without a prediction file."""
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch.distributed as dist

from wilddet3d.unified import video_eval_callback as V

VIDEOS = [('split', f'v{i:02d}', f'videos/v{i:02d}.npz') for i in range(23)]
COST = {v[1]: (i * 7) % 23 + 1 for i, v in enumerate(VIDEOS)}


def _race(claim_dir, ids, out):
    out.put([i for i in ids if V.claim(claim_dir, i)])


def test_claim_is_exclusive_across_processes(tmp_path):
    ids = [f'v{i}' for i in range(200)]
    out = mp.get_context('fork').Queue()
    procs = [mp.get_context('fork').Process(target=_race, args=(tmp_path, ids, out)) for _ in range(8)]
    for p in procs:
        p.start()
    won = [i for _ in procs for i in out.get(timeout=60)]
    for p in procs:
        p.join()
    assert sorted(won) == sorted(ids)


def _free_port():
    import socket
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        return sock.getsockname()[1]


def _rank(rank, world, port, out_dir, log, cost=None):
    cost = cost or COST
    os.environ.update(MASTER_ADDR='127.0.0.1', MASTER_PORT=str(port))
    dist.init_process_group('gloo', rank=rank, world_size=world)
    import wilddet3d.eval.track3d.predictions as P
    import wilddet3d.unified.s2 as S2
    import wilddet3d.wt3d.protocol as PR
    import wilddet3d.wt3d.schema as SC
    V.quick_subset = lambda root, specs: list(VIDEOS)
    V.video_cost = lambda split_dir, video_id: cost[video_id]
    SC.read_video = lambda path: SimpleNamespace(video_id=Path(path).stem)
    SC.prompted_view = lambda video: video
    PR.video_frame_stride = lambda video: 1

    class Runner:
        def predict(self, video, **kwargs):
            time.sleep(0.01 * COST.get(video.video_id, 1))
            with open(log, 'a') as f:
                f.write(json.dumps([rank, video.video_id, time.time()]) + '\n')
            return video.video_id

        def predict_part(self, video, part, **kwargs):
            time.sleep(0.5)
            with open(log, 'a') as f:
                f.write(json.dumps([rank, f'{video.video_id}#{part[0]}/{part[1]}', time.time()]) + '\n')
            return f'{video.video_id}#{part[0]}/{part[1]}'
    S2.unified_runner = lambda *a, **k: Runner()
    S2.merge_parts = lambda parts: '+'.join(sorted(parts))
    P.write_prediction = lambda target, pred: Path(target).write_text(pred)
    P.read_prediction = lambda path: Path(path).read_text()
    callback = V.UnifiedVideoEvalCallback(root='r', splits=[], output_dir=str(out_dir))
    callback.score = lambda videos, pred_dir, failures, seconds: dict(datasets={}, macro={}, seconds=seconds,
                                                                     failures=failures)
    model = SimpleNamespace(training=True, train=lambda mode: None)
    trainer = SimpleNamespace(global_step=7, loggers=[], default_root_dir=str(out_dir))
    import torch
    torch.cuda.current_device = lambda: 0
    torch.cuda.empty_cache = lambda: None
    callback.run(trainer, SimpleNamespace(model=model), epoch=1)
    dist.destroy_process_group()


def _run(tmp_path, port, world=4, cost=None):
    log = tmp_path / 'log.jsonl'
    ctx = mp.get_context('spawn')
    procs = [ctx.Process(target=_rank, args=(r, world, port, tmp_path, log, cost)) for r in range(world)]
    for p in procs:
        p.start()
    for p in procs:
        p.join(120)
        assert p.exitcode == 0
    return [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []


def test_every_video_once_longest_first(tmp_path):
    done = _run(tmp_path, _free_port())
    assert sorted(v for _, v, _ in done) == sorted(COST)
    # each rank's own sequence is non-increasing in cost (it always claims the longest unclaimed video)
    for r in range(4):
        costs = [COST[v] for rank, v, _ in sorted(done, key=lambda x: x[2]) if rank == r]
        assert costs == sorted(costs, reverse=True)
    assert len({r for r, _, _ in done}) == 4
    pred = tmp_path / 'video_eval' / 'epoch_1' / 'pred'
    assert sorted(p.stem for p in pred.glob('*.npz')) == sorted(COST)


def test_rerun_redoes_only_missing_predictions(tmp_path):
    _run(tmp_path, _free_port())
    pred = tmp_path / 'video_eval' / 'epoch_1' / 'pred'
    for vid in ('v03', 'v11'):
        (pred / f'{vid}.npz').unlink()
    (tmp_path / 'log.jsonl').unlink()
    done = _run(tmp_path, _free_port())
    assert sorted(v for _, v, _ in done) == ['v03', 'v11']


def test_long_video_runs_as_parts_and_is_merged(tmp_path):
    cost = dict(COST, v05=10_000)                  # share = (276 + 10000 - 13) / 8 -> v05 in 8 parts
    done = _run(tmp_path, _free_port(), cost=cost)
    names = sorted(v for _, v, _ in done)
    assert names == sorted([v for v in COST if v != 'v05'] + [f'v05#{k}/8' for k in range(8)])
    assert len({r for r, v, _ in done if v.startswith('v05#')}) == 4          # the parts ran on every rank
    pred = tmp_path / 'video_eval' / 'epoch_1' / 'pred'
    assert (pred / 'v05.npz').read_text() == '+'.join(sorted(f'v05#{k}/8' for k in range(8)))
    assert sorted(p.stem for p in pred.glob('*.npz')) == sorted(COST)


# ---------------------------------------------------------------- prompt-group parts of one video

class _FakeStream:
    """Deterministic per-group tracker: every output depends on the frame and the group's own history only."""
    def __init__(self):
        import torch
        self.torch = torch

    def encode(self, image, *args):
        return image.mean()

    def new_state(self, n, device, ids, num_frames):
        return dict(ids=self.torch.tensor(ids, dtype=self.torch.float32), acc=self.torch.zeros(len(ids)))

    def step(self, image, state, initial_boxes=None, encoded=None, **kwargs):
        torch = self.torch
        state['acc'] = state['acc'] * 0.5 + encoded + state['ids']
        n = len(state['ids'])
        a = state['acc']
        boxes3d = torch.stack([a, a + 1, a + 2, torch.ones(n), torch.ones(n) * 2, torch.ones(n) * 3,
                               torch.ones(n), torch.zeros(n), torch.zeros(n), torch.zeros(n)], -1)
        boxes2d = torch.stack([a * 0 + 0.1, a * 0 + 0.2, a * 0 + 0.3 + (a % 1) * 0.1, a * 0 + 0.6], -1)
        return dict(object_score_logits=torch.sin(a), boxes2d=boxes2d, head_executed=True, boxes3d=boxes3d)


def _fake_video(seed=0, frames=37, tracks=19):
    rng = np.random.default_rng(seed)
    prompt_rows = rng.integers(0, frames - 3, tracks)
    return SimpleNamespace(video_id='vid', arrays=dict(frame_index=np.arange(frames) * 3, timestamp_s=np.arange(frames) * 0.1), num_frames=frames,
                           track_ids=list(range(100, 100 + tracks)), prompt_rows=prompt_rows)


def _runner(monkeypatch):
    import torch
    import wilddet3d.eval.track3d.runners as R
    from wilddet3d.unified import s2
    from wilddet3d.wt3d.model_inputs import FrameGeometry

    def groups(video):
        out = {}
        for c, r in enumerate(video.prompt_rows):
            out.setdefault(int(r), []).append(c)
        return {r: (cols, np.full((len(cols), 4), 0.5, np.float32)) for r, cols in sorted(out.items())}, [77]
    monkeypatch.setattr(R, 'runnable_groups', groups)
    cls = s2._unified_runner_class()
    runner = cls.__new__(cls)
    runner.torch, runner.device, runner.use_depth, runner.dtype = torch, 'cpu', False, torch.float32
    runner.tracker, runner.provenance, runner.depth_full = _FakeStream(), dict(method_model='fake'), None
    spec = FrameGeometry((480, 640)).spec

    def inputs(video, rows, root):
        n = len(rows)
        images = torch.tensor(rows, dtype=torch.float32).reshape(n, 1, 1, 1).expand(n, 3, 2, 2) * 0.37
        return images, torch.zeros(n, 3, 3), [True] * n, torch.zeros(n, 1, 2, 2), torch.zeros(n, 1, 2, 2), spec
    runner._inputs = inputs
    return runner


def test_partition_groups_covers_every_group_once_and_balances():
    from wilddet3d.unified.s2 import partition_groups
    groups = {r: (list(range(c)), None) for r, c in [(0, 5), (3, 1), (10, 8), (11, 2), (30, 30), (31, 1)]}
    for n in (1, 2, 3, 8):
        parts = partition_groups(groups, 40, 2, n)
        assert sorted(p for part in parts for p in part) == sorted(groups)
        assert parts == partition_groups(dict(reversed(list(groups.items()))), 40, 2, n)   # order-independent
    assert sum(1 for p in partition_groups(groups, 40, 2, 8) if not p) == 2                 # 6 groups, 8 parts


def test_merged_parts_equal_the_unsplit_prediction(monkeypatch):
    from wilddet3d.unified.s2 import merge_parts
    runner = _runner(monkeypatch)
    for seed in range(3):
        video = _fake_video(seed)
        full = runner.predict(video, frame_stride=2, chunk=5, shared_backbone=True)
        for n in (2, 3, 7):
            parts = [runner.predict_part(video, (k, n), frame_stride=2, chunk=5) for k in range(n)]
            merged = merge_parts(list(reversed(parts)))
            for f in ('presence_score', 'has_box3d', 'center_cam', 'dimensions', 'R_cam', 'bbox2D', 'frame_index',
                      'track_id'):
                np.testing.assert_array_equal(getattr(merged, f), getattr(full, f), err_msg=f'{f} n={n}')
            assert merged.meta == dict(full.meta, parts=n)
            assert full.presence_score.any() and full.has_box3d.any()


def test_merge_rejects_missing_parts(monkeypatch):
    import pytest
    from wilddet3d.unified.s2 import merge_parts
    runner = _runner(monkeypatch)
    video = _fake_video()
    parts = [runner.predict_part(video, (k, 3), frame_stride=1) for k in (0, 2)]
    with pytest.raises(ValueError, match='incomplete parts'):
        merge_parts(parts)


def test_work_units_split_only_long_videos():
    videos = [('s', f'v{i}', 'p') for i in range(6)]
    units = V.work_units(videos, [100, 1, 1, 1, 1, 1], world=4)       # share = 105 / 8
    n = {v[1]: m for v, k, m in units}
    assert n == dict(v0=8, v1=1, v2=1, v3=1, v4=1, v5=1)              # capped at MAX_PARTS
    assert [u[0][1] for u in units[:8]] == ['v0'] * 8 and sorted(k for v, k, m in units if v[1] == 'v0') == list(range(8))
