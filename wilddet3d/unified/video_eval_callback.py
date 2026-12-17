"""In-loop WT3D video benchmark evaluation of the unified model (S2), every N training epochs.

The ranks share a fixed video list (a quick subset of the WT3D benchmarks, see ``quick_subset``) as a
dynamic work queue, longest first (``video_cost``, ``work_units``: the longest videos split into prompt-group
parts that are merged again; each rank claims its next unit on the shared output directory, ``claim``), and
run each unit with the unified tracker (``s2.unified_runner``: the same per-frame path as training),
writes ``wt3d_pred`` files to <output_dir>/video_eval/epoch_<k>/pred, and rank 0 scores them with the
standard evaluator (``evaluate_videos``, auto ~2 FPS stride per dataset) and logs
``video/<dataset>/<metric>`` plus the real-GT macro average. Predictions are kept on disk.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from vis4d.engine.callbacks.base import Callback

LOGGED = ('AUC', 'AUC_SA', 'Success@0.5', 'ATE', 'AOE', 'ASE', 'presence_F1max', 'AUC_2D', 'WTS')


def quick_subset(root, specs):
    """specs: [(split relative to <root>/wt3d_v1, max videos or None)] -> [(split_dir, video_id)], evenly
    spaced in each split's index (deterministic)."""
    from wilddet3d.wt3d.schema import read_index
    out = []
    for split, limit in specs:
        d = Path(root) / 'wt3d_v1' / split
        rows = read_index(d)
        if limit and limit < len(rows):
            rows = [rows[int(i)] for i in np.linspace(0, len(rows) - 1, limit).round().astype(int)]
        out += [(str(d), r['video_id'], r['path']) for r in rows]
    return out


def video_cost(split_dir, video_id):
    """Estimated eval cost of one video, frames x (1 + tracks) from its split index (log-correlation 0.87
    with the measured time of the s2_v3 epoch-1 quick evaluation)."""
    row = _index_rows(split_dir)[video_id]
    return int(row['num_frames']) * (1 + int(row['num_tracks']))


_INDEX = {}


def _index_rows(split_dir):
    from wilddet3d.wt3d.schema import read_index
    if split_dir not in _INDEX:
        _INDEX[split_dir] = {r['video_id']: r for r in read_index(Path(split_dir))}
    return _INDEX[split_dir]


def claim(claim_dir, video_id):
    """True for exactly one caller per (claim_dir, video): atomic exclusive create on the shared filesystem."""
    try:
        os.close(os.open(Path(claim_dir) / video_id, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
        return True
    except FileExistsError:
        return False


MAX_PARTS = 8


def work_units(videos, costs, world, max_parts=MAX_PARTS):
    """[(video, k, n)] longest unit first: a video costing more than half a rank's fair share
    (sum(costs) / world) is split into n prompt-group parts (``s2.partition_groups``), so no single video
    bounds the evaluation time (s2_v3: one 24 min CA-1M video vs a 19 min fair share)."""
    share = sum(costs) / (2 * world)
    units = []
    for video, cost in zip(videos, costs):
        n = int(min(max_parts, max(1, np.ceil(cost / share)))) if share > 0 else 1
        units += [(video, k, n, cost / n) for k in range(n)]
    units.sort(key=lambda u: -u[3])
    return [u[:3] for u in units]


class UnifiedVideoEvalCallback(Callback):
    def __init__(self, *args, root, splits, every_epochs=1, output_dir=None, use_depth=True, box2d_source='mask',
                 target_fps=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.root, self.splits = str(root), [tuple(s) for s in splits]
        self.every, self.output_dir, self.use_depth = int(every_epochs), output_dir, bool(use_depth)
        self.box2d_source = box2d_source     # 'mask' (tight box of the predicted mask) or 'head' (deprecated 2D box head)
        # frame rate of the predicted / scored grid (None: the benchmark's ~2 FPS rule, protocol.TARGET_FPS)
        self.target_fps = None if target_fps is None else float(target_fps)

    # Prompt-group splits tried, in order, when a whole video does not fit on one GPU.
    OOM_RETRY_PARTS = (2, 4, 8, 16)

    def _predict_whole(self, runner, video, stride):
        """One video on this rank. The shared-backbone path keeps the tracker state of every prompt group in
        memory for the whole video, so videos with many concurrent groups (ADT, CA-1M: 50-180 groups, 250-380
        tracks) ran out of memory and were scored as complete misses. On CUDA OOM the video is redone as n
        ``predict_part`` parts run one after another on this rank and merged (``merge_parts``): each group's
        tracker state and each frame's encoding are independent of the other groups, so the prediction is the
        same, only slower."""
        from .s2 import merge_parts
        try:
            return runner.predict(video, root=self.root, frame_stride=stride, shared_backbone=True)
        except torch.cuda.OutOfMemoryError:
            pass                     # the failed attempt's tensors are released when the exception is cleared
        for n in self.OOM_RETRY_PARTS:
            torch.cuda.empty_cache()
            try:
                parts = [runner.predict_part(video, (k, n), root=self.root, frame_stride=stride) for k in range(n)]
            except torch.cuda.OutOfMemoryError:
                continue
            pred = merge_parts(parts)
            pred.meta['oom_retry_parts'] = n
            print(f'[video eval] {video.video_id}: out of memory as one unit, predicted as {n} parts', flush=True)
            return pred
        raise RuntimeError(f'{video.video_id}: out of memory even as {self.OOM_RETRY_PARTS[-1]} parts')

    def _stride(self, video):
        from wilddet3d.wt3d.protocol import video_frame_stride
        return video_frame_stride(video) if self.target_fps is None else video_frame_stride(video, self.target_fps)

    def on_train_epoch_end(self, trainer, pl_module):
        epoch = trainer.current_epoch + 1
        if self.every <= 0 or epoch % self.every:
            return
        self.run(trainer, pl_module, epoch)

    def run(self, trainer, pl_module, epoch):
        from wilddet3d.eval.track3d.predictions import read_prediction, write_prediction
        from wilddet3d.wt3d.protocol import video_frame_stride
        from wilddet3d.wt3d.schema import prompted_view, read_video
        from .s2 import merge_parts, unified_runner
        rank = dist.get_rank() if dist.is_initialized() else 0
        world = dist.get_world_size() if dist.is_initialized() else 1
        out = Path(self.output_dir or trainer.default_root_dir) / 'video_eval' / f'epoch_{epoch}'
        pred_dir, part_dir = out / 'pred', out / 'parts'
        pred_dir.mkdir(parents=True, exist_ok=True)
        part_dir.mkdir(parents=True, exist_ok=True)
        model = pl_module.model.model if hasattr(pl_module.model, 'model') else pl_module.model
        was_training = model.training
        runner = unified_runner(model, dict(epoch=epoch, global_step=int(trainer.global_step)),
                                use_depth=self.use_depth, device=f'cuda:{torch.cuda.current_device()}')
        runner.box2d_source = self.box2d_source
        videos = quick_subset(self.root, self.splits)
        # Dynamic queue of work units, longest first: a static i % world split left most ranks idle behind a
        # few ranks holding several long CA-1M / ADT / EmbodiedScan videos (s2_v3: 35 min), and the longest
        # videos are split into prompt-group parts (``work_units``). Claims live in a fresh directory per run
        # (token from rank 0), so a re-run after a crash redoes every unit without a prediction file.
        token = [f'{time.time_ns()}'] if rank == 0 else [None]
        if dist.is_initialized():
            dist.broadcast_object_list(token, src=0)
        claim_dir = out / 'claims' / token[0]
        claim_dir.mkdir(parents=True, exist_ok=True)
        units = work_units(videos, [video_cost(v[0], v[1]) for v in videos], world)
        started, failures = time.time(), []
        try:
            for (split_dir, video_id, path), k, n in units:
                target = pred_dir / f'{video_id}.npz'
                part = part_dir / f'{video_id}.part{k}of{n}.npz'
                if target.exists() or (n > 1 and part.exists()) or not claim(claim_dir, f'{video_id}.part{k}of{n}'):
                    continue
                try:
                    video = prompted_view(read_video(Path(split_dir) / path))
                    if video is None:
                        continue
                    stride = self._stride(video)
                    if n == 1:
                        write_prediction(target, self._predict_whole(runner, video, stride))
                    else:
                        write_prediction(part, runner.predict_part(video, (k, n), root=self.root, frame_stride=stride))
                except Exception as error:  # noqa: BLE001 -- reported, evaluation continues
                    failures.append(f'{video_id} part {k}/{n}: {type(error).__name__}: {error}')
        finally:
            model.train(was_training)
            torch.cuda.empty_cache()
        if dist.is_initialized():
            gathered = [None] * world
            dist.all_gather_object(gathered, failures)
            failures = [f for part in gathered for f in part]
            dist.barrier()
        if rank == 0:
            for (split_dir, video_id, path), k, n in units:
                target = pred_dir / f'{video_id}.npz'
                if k or n == 1 or target.exists():
                    continue
                files = [part_dir / f'{video_id}.part{j}of{n}.npz' for j in range(n)]
                if all(f.exists() for f in files):
                    write_prediction(target, merge_parts([read_prediction(f) for f in files]))
                elif not any(video_id in f for f in failures):
                    failures.append(f'{video_id}: missing parts {[f.name for f in files if not f.exists()]}')
        if rank == 0:
            report = self.score(videos, pred_dir, failures, time.time() - started)
            (out / 'report.json').write_text(json.dumps(report, indent=1, default=float))
            # Written straight to the logger on rank 0 (no Lightning result collection: the other ranks
            # log nothing, and epoch-level reduction of rank-0-only keys can stall DDP).
            metrics = {f'video/{name}/{k}': float(v[k]) for name, v in report['datasets'].items()
                       for k in LOGGED if np.isfinite(v.get(k, np.nan))}
            metrics.update({f'video/macro/{k}': float(v) for k, v in report['macro'].items() if np.isfinite(v)})
            for logger in trainer.loggers:
                logger.log_metrics(metrics, step=int(trainer.global_step))
                logger.save()
            print(f'[video eval] epoch {epoch}: macro {json.dumps(report["macro"])} '
                  f'({report["seconds"]:.0f}s, {len(failures)} failures)', flush=True)
        if dist.is_initialized():
            dist.barrier()

    def score(self, videos, pred_dir, failures, seconds):
        from wilddet3d.eval.track3d import metrics as M
        from wilddet3d.eval.track3d.evaluate import HEADLINE
        from wilddet3d.eval.track3d.predictions import align, read_predictions
        from wilddet3d.wt3d.protocol import video_frame_stride
        from wilddet3d.wt3d.schema import prompted_view, read_video
        predictions = read_predictions(str(pred_dir))
        by_split = {}
        for split_dir, video_id, path in videos:
            by_split.setdefault(split_dir, []).append(path)
        report = dict(datasets={}, failures=failures, seconds=seconds)
        real = []
        for split_dir, paths in by_split.items():
            vids = [v for v in (prompted_view(read_video(Path(split_dir) / p)) for p in paths) if v is not None]
            if not vids:
                continue
            name = f'{vids[0].meta["dataset"]}/{vids[0].meta["split"]}'
            # M.build_table with each video scored at its own auto stride (the stride it was predicted at)
            parts, offset = [], 0
            for i, v in enumerate(vids):
                config = replace(M.MetricConfig(), frame_stride=self._stride(v), bootstrap=0)
                parts.append(M.frame_table(v, align(predictions.get(v.video_id), v), config, video_index=i,
                                           track_offset=offset))
                offset += v.num_tracks
            rows, tracks = {}, {}
            for r, t, _ in parts:
                for k, val in r.items():
                    rows.setdefault(k, []).append(val)
                for k, val in t.items():
                    tracks.setdefault(k, []).append(val)
            table = M.Table(rows={k: np.concatenate(v) for k, v in rows.items()},
                            tracks={k: np.concatenate(v) for k, v in tracks.items()}, videos=[p[2] for p in parts])
            result = {'summary': M.summarize(table, replace(M.MetricConfig(), bootstrap=0))}
            summary = {k: float(v) for k, v in result['summary'].items() if isinstance(v, (int, float))}
            summary['videos'] = len(vids)
            report['datasets'][name] = summary
            if vids[0].meta['gt_quality'] != 'pseudo':
                real.append(summary)
        report['macro'] = {k: float(np.nanmean([s.get(k, np.nan) for s in real])) for k in HEADLINE
                           if real and any(np.isfinite(s.get(k, np.nan)) for s in real)}
        from wilddet3d.wt3d.suites import group_means
        report['groups'] = {k: group_means(report['datasets'], k) for k in ('AUC', 'AUC_given_2D')}
        return report
