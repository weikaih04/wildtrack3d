"""Benchmark v2 statistics per split (docs/WT3D_BENCHMARK.md): videos, tracks, tracks prompted under the
conversion rule (wt3d_prompt_v2, stored) and the benchmark rule (wt3d_prompt_v3), present frames before the
prompt (not covered), and scored frames (GT present with usable 3D, ~2 FPS grid after the prompt).

usage: python scripts/eval/benchmark_stats.py OUT.json [--root WT3D_ROOT] [--suite full|fast] [--workers 8]
"""
from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np


def video_stats(path):
    from wilddet3d.wt3d.protocol import EVAL_PROMPT_RULE, PROMPT_RULE, choose_prompt, video_frame_stride
    from wilddet3d.wt3d.schema import PRESENT, SOURCE, read_video
    video = read_video(path)
    a = video.arrays
    stride = video_frame_stride(video)
    out = dict(tracks=video.num_tracks, v2=0, v3=0, before_prompt_v2=0, before_prompt_v3=0, scored_v2=0, scored_v3=0,
               gt3d_tracks=0)
    usable = a['valid3D'] & np.isin(a['box3d_source'], [SOURCE['measured'], SOURCE['manual']])
    rows_of = {int(f): r for r, f in enumerate(a['frame_index'])}
    for c in range(video.num_tracks):
        present = a['presence'][:, c] == PRESENT
        if (present & usable[:, c]).any():
            out['gt3d_tracks'] += 1
        first = np.flatnonzero(present)
        for rule, tag in ((PROMPT_RULE, 'v2'), (EVAL_PROMPT_RULE, 'v3')):
            prompt = choose_prompt(a, c, rule)
            if prompt is None:
                continue
            r = rows_of[prompt['frame_index']]
            out[tag] += 1
            out[f'before_prompt_{tag}'] += int((first < r).sum())
            grid = np.zeros(len(present), bool)
            grid[r + stride::stride] = True
            out[f'scored_{tag}'] += int((grid & present & a['valid3D'][:, c]).sum())
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('out', type=Path)
    parser.add_argument('--root', default=os.environ.get('WT3D_ROOT') or os.path.join(os.environ.get('WT3D_WORKSPACE') or str(Path(__file__).resolve().parents[2]), 'data/wt3d'))
    parser.add_argument('--suite', default='full', choices=('full', 'fast'))
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    from wilddet3d.wt3d.schema import read_index
    from wilddet3d.wt3d.suites import splits
    from wilddet3d.unified.video_eval_callback import quick_subset
    result = {}
    for split, cap in splits(args.suite):
        videos = quick_subset(args.root, [(split, cap)])
        paths = [str(Path(d) / p) for d, _, p in videos]
        with ProcessPoolExecutor(args.workers) as pool:
            per_video = list(pool.map(video_stats, paths, chunksize=4))
        total = {k: sum(v[k] for v in per_video) for k in per_video[0]} if per_video else {}
        total['videos'] = len(per_video)
        total['index_videos'] = len(read_index(Path(args.root) / 'wt3d_v1' / split))
        result[split] = total
        print(split, json.dumps(total), flush=True)
    args.out.write_text(json.dumps(result, indent=1))


if __name__ == '__main__':
    main()
