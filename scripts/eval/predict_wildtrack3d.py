"""Write wt3d_pred files for WT3D-Video splits with a WildTrack3D V2 checkpoint (one GPU per shard).

    CUDA_VISIBLE_DEVICES=3 python scripts/eval/predict_wildtrack3d.py --ckpt CKPT \
        --gt WT3D_ROOT/wt3d_v1/sav/heldout --out runs/sav_step20000 --frame-stride 3 --shard 0/4
Then: python -m wilddet3d.eval.track3d.cli --gt ... --pred runs/sav_step20000 --frame-stride 3 --out report.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from wilddet3d.eval.track3d.predictions import write_prediction  # noqa: E402
from wilddet3d.wt3d.protocol import video_frame_stride  # noqa: E402
from wilddet3d.eval.track3d.runners import WildTrack3DRunner  # noqa: E402
from wilddet3d.wt3d.schema import prompted_view, read_index, read_video  # noqa: E402


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--ckpt', required=True)
    parser.add_argument('--gt', action='append', required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--frame-stride', default='1',
                        help="predict every k-th stored frame; 'auto' = ~2 FPS (protocol.frame_stride, the training rule)")
    parser.add_argument('--shard', default='0/1')
    parser.add_argument('--limit', type=int)
    parser.add_argument('--no-depth', action='store_true')
    parser.add_argument('--shared-backbone', action='store_true',
                        help='encode each frame once for all prompt groups (bit-identical, much faster on CA-1M)')
    parser.add_argument('--root', help='WT3D_ROOT root for relative paths (default: WT3D_ROOT or built-in)')
    args = parser.parse_args(argv)
    index, count = (int(x) for x in args.shard.split('/'))
    jobs = []
    for split in args.gt:
        for row in read_index(split):
            jobs.append(Path(split)/row['path'])
    jobs = jobs[:args.limit][index::count]
    runner = WildTrack3DRunner(args.ckpt, use_depth=not args.no_depth)
    args.out.mkdir(parents=True, exist_ok=True)
    failures, started = [], time.time()
    for k, path in enumerate(jobs):
        video = prompted_view(read_video(path))   # only prompted tracks are tracked and scored
        if video is None:
            continue
        target = args.out/f'{video.video_id}.npz'
        if target.exists():
            continue
        try:
            stride = video_frame_stride(video) if args.frame_stride == 'auto' else int(args.frame_stride)
            write_prediction(target, runner.predict(video, root=args.root, frame_stride=stride,
                                                      shared_backbone=args.shared_backbone))
        except Exception as error:
            failures.append(dict(video=str(path), error=f'{type(error).__name__}: {error}', trace=traceback.format_exc(limit=4)))
            print(f'FAILED {path}: {error}', flush=True)
        if (k + 1) % 10 == 0:
            print(f'shard {index}/{count}: {k+1}/{len(jobs)} videos, {time.time()-started:.0f}s', flush=True)
    (args.out/f'_shard{index}of{count}.json').write_text(json.dumps(dict(
        videos=len(jobs), failures=failures, seconds=time.time()-started, provenance=runner.provenance), indent=1))
    print(f'done: {len(jobs)} videos, {len(failures)} failures, {time.time()-started:.0f}s')


if __name__ == '__main__':
    main()
