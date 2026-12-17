"""Vis4D ``Evaluator`` for prompted 3D tracking (a thin wrapper over ``evaluate``).

``process_batch`` takes, per sample, the sequence name, frame id, track ids and per-track
presence scores with optional Vis4D ``boxes3d`` [N, 10] (NaN rows = no box) and ``boxes2d``
[N, 4]. Predictions are accumulated per (video, frame, track), gathered across ranks and scored
against the WT3D-Video splits given at construction.
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
from vis4d.eval.base import Evaluator

from wilddet3d.wt3d import boxes as box_ops
from .evaluate import evaluate, render_markdown, write_report
from .metrics import MetricConfig
from .predictions import empty, write_prediction

LOGGED = ('AUC', 'AUC_SA', 'NP_AUC', 'ATE', 'AOE', 'ASE', 'presence_F1max', 'absent_FP_rate', 'lost_fraction',
          'center_jitter', 'flip_rate', 'WTS')


def _numpy(x):
    if x is None:
        return None
    if hasattr(x, 'detach'):
        x = x.detach().float().cpu().numpy()
    return np.asarray(x)


class Track3DEvaluator(Evaluator):
    def __init__(self, split_dirs, *, config=None, with_strata=False, bootstrap=0, **config_overrides):
        super().__init__()
        self.split_dirs = [str(s) for s in ([split_dirs] if isinstance(split_dirs, (str, Path)) else split_dirs)]
        base = config or MetricConfig()
        self.config = replace(base, bootstrap=int(bootstrap), **config_overrides)
        self.with_strata = with_strata
        self.report = None
        self.reset()

    @property
    def metrics(self):
        return ['track3d']

    def reset(self):
        self._records = {}

    def process_batch(self, sequence_names, frame_ids, track_ids, presence_scores, boxes3d=None, boxes2d=None):
        for i, video in enumerate(sequence_names):
            ids = [int(t) for t in _numpy(track_ids[i]).reshape(-1)]
            scores = _numpy(presence_scores[i]).reshape(-1)
            b3 = None if boxes3d is None else _numpy(boxes3d[i]).reshape(-1, 10)
            b2 = None if boxes2d is None else _numpy(boxes2d[i]).reshape(-1, 4)
            for j, track in enumerate(ids):
                self._records[(str(video), int(_numpy(frame_ids[i])), track)] = (
                    float(scores[j]), None if b3 is None else b3[j], None if b2 is None else b2[j])

    def gather(self, gather_func):
        gathered = gather_func(self._records)
        if gathered is not None:
            merged = {}
            for part in gathered:
                merged.update(part)
            self._records = merged

    def predictions(self):
        """{video_id: VideoPrediction} from the accumulated records."""
        by_video = {}
        for (video, frame, track), value in self._records.items():
            by_video.setdefault(video, {})[(frame, track)] = value
        out = {}
        for video, items in by_video.items():
            frames = sorted({f for f, _ in items})
            tracks = sorted({t for _, t in items})
            with_2d = any(v[2] is not None for v in items.values())
            pred = empty(video, frames, tracks, with_bbox2d=with_2d)
            fpos, tpos = {f: i for i, f in enumerate(frames)}, {t: j for j, t in enumerate(tracks)}
            for (frame, track), (score, b3, b2) in items.items():
                i, j = fpos[frame], tpos[track]
                pred.presence_score[i, j] = score
                if b3 is not None and np.isfinite(b3).all():
                    center, dims, R = box_ops.from_vis4d(b3[None])
                    if (dims > 0).all():
                        pred.has_box3d[i, j] = True
                        pred.center_cam[i, j], pred.dimensions[i, j], pred.R_cam[i, j] = center[0], dims[0], R[0]
                if with_2d and b2 is not None and np.isfinite(b2).all():
                    pred.bbox2D[i, j] = b2
            out[video] = pred.check()
        return out

    def evaluate(self, metric):
        if metric != 'track3d':
            raise ValueError(f'unknown metric {metric}')
        self.report = evaluate(self.split_dirs, self.predictions(), self.config,
                               with_strata=self.with_strata, with_bootstrap=self.config.bootstrap > 0)
        logs = {}
        for name, result in self.report['datasets'].items():
            for key in LOGGED:
                value = result['summary'].get(key)
                if value is not None:
                    logs[f'{name}/{key}'] = float(value)
        for key, value in self.report.get('macro', {}).items():
            logs[f'macro/{key}'] = float(value)
        return logs, render_markdown(self.report)

    def save(self, metric, output_dir):
        output = Path(output_dir)
        for video, pred in self.predictions().items():
            write_prediction(output/'predictions'/f'{video}.npz', pred)
        if self.report is not None:
            write_report(self.report, output/'report.json', output/'report.md')
