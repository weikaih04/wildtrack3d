"""Metric response to controlled perturbations of GT-copied predictions on a converted split.

Each curve perturbs one factor of the oracle prediction and reports the headline metrics, so the
plot shows every metric reacting to the error it is designed to measure (and ignoring the rest):
centre noise (in GT diagonals), global scale (removed by SA), yaw error, presence flips.

    python scripts/eval/metric_sanity.py --gt WT3D_ROOT/wt3d_v1/sav/heldout --limit 60 --out sanity.json --png sanity.png
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from wilddet3d.eval.track3d import metrics as M  # noqa: E402
from wilddet3d.eval.track3d.predictions import align  # noqa: E402
from wilddet3d.eval.track3d.runners import oracle_prediction  # noqa: E402
from wilddet3d.wt3d.schema import prompted_view, read_index, read_video  # noqa: E402

KEYS = ('AUC', 'AUC_SA', 'NP_AUC', 'ATE', 'ATE_SA', 'AOE', 'ASE', 'presence_F1max', 'absent_FP_rate', 'center_jitter', 'WTS')


def perturbed(video, kind, value, seed):
    rng = np.random.default_rng(seed)
    pred = oracle_prediction(video)
    a = video.arrays
    diag = np.array([np.median(np.linalg.norm(a['dimensions'][a['valid3D'][:, j], j], axis=-1))
                     if a['valid3D'][:, j].any() else 1. for j in range(video.num_tracks)])
    if kind == 'center_noise':
        pred.center_cam += (rng.normal(0, 1, pred.center_cam.shape)*value*diag[None, :, None]/np.sqrt(3)).astype(np.float32)
    elif kind == 'center_bias':
        pred.center_cam += (np.array([1., 0, 0])*value*diag[None, :, None]).astype(np.float32)
    elif kind == 'scale':
        pred.center_cam *= value
        pred.dimensions *= value
    elif kind == 'yaw':
        R = Rotation.from_euler('y', np.full(pred.R_cam.shape[:2], value).reshape(-1, 1), degrees=True).as_matrix()
        pred.R_cam[:] = (pred.R_cam.reshape(-1, 3, 3) @ R).reshape(pred.R_cam.shape)
    elif kind == 'presence_flip':
        flip = rng.random(pred.presence_score.shape) < value
        pred.presence_score[flip] = 1 - pred.presence_score[flip]
    return pred


SWEEPS = {'center_noise': [0, .05, .1, .2, .4, .8], 'center_bias': [0, .1, .25, .5, 1.],
          'scale': [.6, .8, .9, 1., 1.1, 1.25, 1.5], 'yaw': [0, 5, 15, 30, 60, 90], 'presence_flip': [0, .05, .1, .2, .4]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--gt', required=True)
    parser.add_argument('--limit', type=int, default=60)
    parser.add_argument('--out', required=True)
    parser.add_argument('--png')
    args = parser.parse_args(argv)
    videos = [v for v in (prompted_view(read_video(Path(args.gt)/r['path'])) for r in read_index(args.gt)[:args.limit]) if v]
    config = replace(M.MetricConfig(), bootstrap=0)
    results = {}
    for kind, values in SWEEPS.items():
        results[kind] = []
        for value in values:
            pairs = [(v, align(perturbed(v, kind, value, seed=i), v)) for i, v in enumerate(videos)]
            summary = M.summarize(M.build_table(pairs, config), config)
            results[kind].append(dict(value=value, **{k: summary.get(k) for k in KEYS}))
            print(kind, value, {k: round(summary.get(k, np.nan), 3) for k in ('AUC', 'AUC_SA', 'ATE', 'AOE', 'presence_F1max')}, flush=True)
    Path(args.out).write_text(json.dumps(dict(gt=args.gt, videos=len(videos), sweeps=results), indent=1))
    if args.png:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        shown = {'center_noise': ('AUC', 'NP_AUC', 'ATE'), 'center_bias': ('AUC', 'NP_AUC', 'ATE', 'center_jitter'),
                 'scale': ('AUC', 'AUC_SA', 'ATE', 'ATE_SA'), 'yaw': ('AUC', 'AOE', 'NP_AUC'),
                 'presence_flip': ('AUC', 'presence_F1max', 'absent_FP_rate', 'ATE')}
        xlabel = {'center_noise': 'centre noise σ (GT diagonals)', 'center_bias': 'centre offset (GT diagonals)',
                  'scale': 'global scale of predictions', 'yaw': 'yaw error (deg)', 'presence_flip': 'fraction of presence flips'}
        fig, axes = plt.subplots(1, len(SWEEPS), figsize=(4.2*len(SWEEPS), 3.4))
        for ax, (kind, rows) in zip(axes, results.items()):
            x = [r['value'] for r in rows]
            for key in shown[kind]:
                y = [r[key] for r in rows]
                if key == 'AOE':
                    y = [v/90 if v is not None else None for v in y]
                    key = 'AOE / 90°'
                ax.plot(x, y, marker='o', label=key)
            ax.set_xlabel(xlabel[kind])
            ax.set_ylim(-0.02, 1.02)
            ax.grid(alpha=.3)
            ax.legend(fontsize=8, loc='center right' if kind == 'center_noise' else 'best')
            if kind == 'center_noise':  # jitter is in GT diagonals / s^2, not [0, 1]: own log axis
                twin = ax.twinx()
                jit = [max(r['center_jitter'] or 0, 1e-3) for r in rows]
                twin.plot(x, jit, marker='s', color='tab:red', label='center_jitter (diag/s², right)')
                twin.set_yscale('log')
                twin.legend(fontsize=8, loc='upper center')
        fig.tight_layout()
        fig.savefig(args.png, dpi=130)


if __name__ == '__main__':
    main()
