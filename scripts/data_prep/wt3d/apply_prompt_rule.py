"""Re-choose prompts of converted WT3D splits with the shared rule (``protocol.PROMPT_RULE``, in place).

Each video is rewritten through ``write_video`` (full validation); ``index.jsonl`` is rewritten and
``prompt_rule_report.json`` records every moved and unprompted track. Tracks without an eligible
prompt frame keep ``prompt = None`` (datasets with training data); ``--drop-unprompted`` removes
them instead (benchmark-only datasets, as their converters do).

    python scripts/data_prep/wt3d/apply_prompt_rule.py --split ROOT/wt3d_v1/sailvos3d/heldout [--dry-run]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from wilddet3d.wt3d.protocol import PROMPT_RULE, apply_prompt_rule  # noqa: E402
from wilddet3d.wt3d.schema import read_index, read_video, write_index, write_video  # noqa: E402


def reprompt(job):
    """Re-prompt one video file; returns (row or None, dropped ids, moved {track: [old, new]})."""
    split, row, dry_run, drop = job
    video = read_video(split/row['path'])
    before = {t['track_id']: (t.get('prompt') or {}).get('frame_index') for t in video.meta['tracks']}
    meta, arrays, dropped = apply_prompt_rule(video.meta, video.arrays, keep_unprompted=not drop)
    if meta is None:
        if not dry_run:
            (split/row['path']).unlink()
        return None, dropped, {}
    moved = {t['track_id']: [before[t['track_id']], (t['prompt'] or {}).get('frame_index')] for t in meta['tracks']
             if before[t['track_id']] != (t['prompt'] or {}).get('frame_index')}
    if dry_run:
        return row, dropped, moved
    info, _ = write_video(split/row['path'], meta, arrays)
    return dict(info, path=row['path']), dropped, moved


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--split', type=Path, required=True)
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--drop-unprompted', action='store_true')
    parser.add_argument('--workers', type=int, default=1)
    args = parser.parse_args(argv)
    index = read_index(args.split)
    jobs = [(args.split, row, args.dry_run, args.drop_unprompted) for row in index]
    if args.workers > 1:
        from multiprocessing import Pool
        with Pool(args.workers) as pool:
            results = pool.map(reprompt, jobs, chunksize=8)
    else:
        results = [reprompt(job) for job in jobs]
    rows, report = [], dict(rule=PROMPT_RULE, videos_removed=[], tracks_dropped={}, tracks_moved={})
    for old, (row, dropped, moved) in zip(index, results):
        if dropped:
            report['tracks_dropped'][old['video_id']] = dropped
        if moved:
            report['tracks_moved'][old['video_id']] = moved
        if row is None:
            report['videos_removed'].append(old['video_id'])
        else:
            rows.append(row)
    if not args.dry_run:
        write_index(args.split, rows)
    report.update(videos=len(rows), dropped=sum(len(v) for v in report['tracks_dropped'].values()),
                  moved=sum(len(v) for v in report['tracks_moved'].values()))
    out = args.split/('prompt_rule_report.dry_run.json' if args.dry_run else 'prompt_rule_report.json')
    out.write_text(json.dumps(report, indent=1))
    print(json.dumps({k: report[k] for k in ('rule', 'videos', 'dropped', 'moved')}),
          'videos removed:', len(report['videos_removed']))


if __name__ == '__main__':
    main()
