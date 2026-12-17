"""Evaluate prompted 3D tracking predictions on WT3D-Video splits; JSON and Markdown reports.

Datasets are reported separately; ``macro`` averages headline metrics over datasets whose GT is
human or synthetic. Pseudo-GT datasets (e.g. SA-V) appear only on their own.
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from . import metrics as M
from .predictions import align
from wilddet3d.wt3d.protocol import video_frame_stride
from wilddet3d.wt3d.schema import iter_videos

HEADLINE = ('AUC', 'AUC_SA', 'AUC_presence_aware', 'Success@0.25', 'Success@0.5', 'NP_AUC', 'NP@0.5', 'ATE', 'ATE_SA', 'AOE',
            'Acc@30deg', 'ASE', 'presence_F1max', 'absent_FP_rate', 'redetect_AUC', 'lost_fraction', 'lost_fraction_2d',
            'center_jitter', 'rotation_rate_error', 'flip_rate', 'AUC_2D', 'WTS')


def evaluate_videos(videos, predictions, config=M.MetricConfig(), *, with_strata=True, with_bootstrap=True):
    """videos: iterable of Video (one dataset); predictions: {video_id: VideoPrediction}."""
    pairs, missing, stride_notes = [], [], set()
    for video in videos:
        pred = predictions.get(video.video_id)
        if pred is None:
            missing.append(video.video_id)
        else:
            stride = int(pred.meta.get('frame_stride', 1) or 1)
            if stride > config.frame_stride:
                raise ValueError(f'{video.video_id}: predictions were made every {stride} frames but the '
                                 f'evaluation scores every {config.frame_stride}; set frame_stride={stride}')
            if stride != config.frame_stride:
                stride_notes.add(stride)
        pairs.append((video, align(pred, video)))
    table = M.build_table(pairs, config)
    result = {'summary': M.summarize(table, config), 'videos_without_predictions': missing,
              'prediction_strides_finer_than_scored': sorted(stride_notes), 'videos': table.videos}
    if with_strata and len(table):
        result['strata'] = M.strata(table, config)
    if with_bootstrap and len(table):
        result['ci95'] = M.bootstrap(table, config)
    return result


def evaluate(split_dirs, predictions, config=M.MetricConfig(), **kwargs):
    """{dataset: result} for each WT3D split directory, plus a macro average over real-GT datasets."""
    report = {'config': {k: (list(v) if isinstance(v, tuple) else v) for k, v in asdict(config).items()},
              'datasets': {}}
    for split_dir in split_dirs:
        videos = list(iter_videos(split_dir, prompted_only=True))  # unprompted tracks are not scored
        if not videos:
            continue
        name = f'{videos[0].meta["dataset"]}/{videos[0].meta["split"]}'
        split_config = config
        if not config.frame_stride:     # auto: the shared ~2 FPS rule, one stride per dataset
            strides = {video_frame_stride(v) for v in videos}
            if len(strides) != 1:
                raise ValueError(f'{name}: videos need different auto strides {sorted(strides)}; pass --frame-stride')
            split_config = replace(config, frame_stride=strides.pop())
        result = evaluate_videos(videos, predictions, split_config, **kwargs)
        result['frame_stride'] = split_config.frame_stride
        result['gt_quality'] = videos[0].meta['gt_quality']
        result['split_dir'] = str(split_dir)
        report['datasets'][name] = result
    known = {v['video_id'] for r in report['datasets'].values() for v in r['videos']}
    report['predictions_without_gt'] = sorted(set(predictions) - known)
    real = [r['summary'] for r in report['datasets'].values() if r['gt_quality'] != 'pseudo']
    report['macro'] = {k: float(np.nanmean([s.get(k, np.nan) for s in real]))
                       for k in HEADLINE if real and any(np.isfinite(s.get(k, np.nan)) for s in real)}
    return report


def _fmt(value):
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return '–'
    return f'{value:.3f}' if isinstance(value, float) else str(value)


def render_markdown(report, columns=HEADLINE):
    names = list(report['datasets'])
    used = [c for c in columns if any(c in report['datasets'][n]['summary'] for n in names)]
    lines = ['| dataset | GT | videos | tracks | ' + ' | '.join(used) + ' |',
             '|---|---|---:|---:|' + '---:|'*len(used)]
    for n in names:
        r = report['datasets'][n]
        s = r['summary']
        lines.append(f'| {n} | {r["gt_quality"]} | {s.get("videos", 0)} | {s.get("tracks", 0)} | '
                     + ' | '.join(_fmt(s.get(c)) for c in used) + ' |')
    if report.get('macro'):
        lines.append('| **macro (real GT)** | | | | ' + ' | '.join(_fmt(report['macro'].get(c)) for c in used) + ' |')
    return '\n'.join(lines) + '\n'


def write_report(report, path_json, path_md=None):
    def default(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        raise TypeError(type(o))
    def clean(o):  # standard JSON: NaN/inf -> null
        if isinstance(o, dict):
            return {k: clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [clean(v) for v in o]
        if isinstance(o, (float, np.floating)) and not math.isfinite(float(o)):
            return None
        return o
    Path(path_json).parent.mkdir(parents=True, exist_ok=True)
    Path(path_json).write_text(json.dumps(clean(report), indent=1, default=default, allow_nan=False))
    if path_md:
        Path(path_md).write_text(render_markdown(report))
