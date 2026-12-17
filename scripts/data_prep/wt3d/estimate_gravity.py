"""Estimate one gravity direction per video of a WT3D split with G3T (wilddet3d.wt3d.gravity).

Writes <out>/<dataset>_<split>.shard<i>.jsonl, one row per video: video_id, down_world (world frame of
the file's world_from_camera), method (g3t_v1), frames used, inliers, spread_deg / spread_max_deg
(median / max angle of the per-frame estimates to the mean). Converters read it to relabel boxes so that local y points down.

    WT3D_G3T_CODE=<g3t checkout> python scripts/data_prep/wt3d/estimate_gravity.py --split hoi4d/train \
        --out data/wt3d/raw/hoi4d/_checks/gravity_g3t [--shard 0 --num-shards 4] [--weights <dir or HF id>]
"""
import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from wilddet3d.wt3d import gravity as G  # noqa: E402
from wilddet3d.wt3d.schema import data_root, read_index, read_video  # noqa: E402


def _load(path, frames, root):
    v = read_video(path)
    return G.video_frames(v, count=frames, root=root), v.arrays.get('world_from_camera')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--root', default=str(data_root()))
    ap.add_argument('--split', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--frames', type=int, default=24)
    ap.add_argument('--shard', type=int, default=0)
    ap.add_argument('--num-shards', type=int, default=1)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--workers', type=int, default=8, help='CPU processes decoding frames')
    ap.add_argument('--prefetch', type=int, default=16, help='videos decoded ahead of the GPU')
    ap.add_argument('--weights', default=None, help='G3T weights dir or HF id (default $WT3D_G3T_WEIGHTS / thatbrguy/g3t)')
    a = ap.parse_args()
    d = Path(a.root) / 'wt3d_v1' / a.split
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{a.split.replace('/', '_')}.shard{a.shard}.jsonl"
    done = set()   # videos already estimated by any shard file of this split (re-sharding keeps finished work)
    for f in out.glob(f"{a.split.replace('/', '_')}.shard*.jsonl"):
        for line in f.read_text().splitlines():
            try:
                done.add(json.loads(line)['video_id'])
            except (json.JSONDecodeError, KeyError):   # a line cut by an interrupted run is redone
                pass
    todo = [r for r in read_index(d)[a.shard::a.num_shards] if r['video_id'] not in done]
    jobs = [(str(d / r['path']), a.frames, a.root) for r in todo]
    with path.open('a') as f, ProcessPoolExecutor(a.workers) as pool:   # workers forked before CUDA starts
        pending = [pool.submit(_load, *j) for j in jobs[:a.prefetch]]
        est = G.GravityEstimator(a.device, weights=a.weights)
        # frames are decoded and resized by CPU workers, a few videos ahead of the GPU
        for i, row in enumerate(todo):
            if i + a.prefetch < len(jobs):
                pending.append(pool.submit(_load, *jobs[i + a.prefetch]))
            got, pose = pending[i].result()
            pending[i] = None
            if got is None:
                rec = dict(video_id=row['video_id'], down_world=None, reason='no camera poses')
            else:
                rows, frames = got
                rec = dict(video_id=row['video_id'], **G.world_gravity(pose, rows, est.frames(frames, prepared=True)))
            f.write(json.dumps(rec) + '\n')
            f.flush()
            if (i + 1) % 100 == 0:
                print(f'{i + 1}/{len(todo)}', flush=True)
    print('done', path, flush=True)


if __name__ == '__main__':
    main()
