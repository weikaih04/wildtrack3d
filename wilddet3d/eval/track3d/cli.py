"""Command line: evaluate a prediction directory/jsonl against WT3D-Video splits (no model, no GPU).

    python -m wilddet3d.eval.track3d.cli --gt WT3D_ROOT/wt3d_v1/kitti_tracking/training \
        --pred runs/x/predictions --out runs/x/report.json --md runs/x/report.md
"""
from __future__ import annotations

import argparse
from dataclasses import replace

from .evaluate import evaluate, render_markdown, write_report
from .metrics import MetricConfig
from .predictions import read_predictions


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--gt', action='append', required=True, help='WT3D split directory (repeatable)')
    parser.add_argument('--pred', required=True, help='directory of <video_id>.npz or a jsonl file')
    parser.add_argument('--out', required=True)
    parser.add_argument('--md')
    parser.add_argument('--presence-threshold', type=float, default=0.5)
    parser.add_argument('--frame-stride', default='1',
                        help="score prompt row + k*stride only; 'auto' = ~2 FPS per dataset (protocol.frame_stride)")
    parser.add_argument('--gt-sources', default='measured,manual')
    parser.add_argument('--bootstrap', type=int, default=1000)
    parser.add_argument('--no-strata', action='store_true')
    args = parser.parse_args(argv)
    config = replace(MetricConfig(), presence_threshold=args.presence_threshold, frame_stride=0 if args.frame_stride == 'auto' else int(args.frame_stride),
                     gt_sources=tuple(args.gt_sources.split(',')), bootstrap=args.bootstrap)
    report = evaluate(args.gt, read_predictions(args.pred), config, with_strata=not args.no_strata,
                      with_bootstrap=args.bootstrap > 0)
    write_report(report, args.out, args.md)
    print(render_markdown(report))


if __name__ == '__main__':
    main()
