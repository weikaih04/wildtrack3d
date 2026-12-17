"""Uniform visual tests for converted WT3D splits (and optional predictions).

For K videos per split (deterministic: evenly spaced in the index) this writes
  <out>/<dataset>/<video_id>_sheet.jpg  rows = frames: [GT overlay | depth | BEV]
  <out>/<dataset>/<video_id>.gif        GT (+ prediction in white) and BEV over time
and <out>/manifest.json describing every image (dataset, video, frames, tracks, depth).

    python scripts/eval/render_visual_tests.py --gt WT3D_ROOT/wt3d_v1/kitti_tracking/training --out visual/ [--pred runs/x/pred]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from wilddet3d.eval.track3d import visualize as V  # noqa: E402
from wilddet3d.wt3d.frames import load_frames  # noqa: E402
from wilddet3d.eval.track3d.predictions import align, read_predictions  # noqa: E402
from wilddet3d.wt3d.schema import PRESENT, prompted_view, read_index, read_video  # noqa: E402


def predicted_counts(video, aligned):
    """Per frame: number of present GT tracks that also have a visible predicted 3D box."""
    a = video.arrays
    return ((a['presence'] == PRESENT) & aligned.has_box3d & (aligned.score >= 0.5)).sum(1)


def pick_rows(video, count, aligned=None):
    a = video.arrays
    if aligned is not None:
        # Each track is predicted on its own grid (prompt + k*stride): prefer frames where most present
        # tracks carry a prediction, spread over the video.
        n = predicted_counts(video, aligned)
        good = np.flatnonzero(n >= max(1, np.percentile(n[n > 0], 75))) if (n > 0).any() else np.arange(video.num_frames)
    else:
        good = np.flatnonzero((a['presence'] == PRESENT).any(1) & a['valid3D'].any(1))
    if not len(good):
        good = np.arange(video.num_frames)
    return sorted({int(good[i]) for i in np.linspace(0, len(good)-1, min(count, len(good))).astype(int)})


def gif(video, path, rows, aligned, root, height=320, fps=4):
    import imageio.v2 as imageio
    frames = []
    for row, image in zip(rows, load_frames(video, rows, root=root)):
        tile = V._fit(V.render_frame(video, row, image, predictions=V.predictions_at(aligned, video, row)), height)
        bev = V._fit(V.bev_image(video, list(range(0, row+1))[-60:]), height)
        frames.append(np.concatenate([tile, bev], 1))
    imageio.mimsave(path, frames, duration=1000/fps, loop=0)   # imageio>=2.28 pillow plugin: milliseconds


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--gt', action='append', required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--pred', help='prediction directory (optional)')
    parser.add_argument('--videos', type=int, default=4)
    parser.add_argument('--frames', type=int, default=3)
    parser.add_argument('--gif-frames', type=int, default=24)
    parser.add_argument('--gif-videos', type=int, default=2, help='animate the first N videos of each split')
    parser.add_argument('--draw-down', action='store_true', help="arrow along every box's local y (down) + the gravity")
    parser.add_argument('--root')
    args = parser.parse_args(argv)
    V.DRAW_DOWN = args.draw_down
    predictions = read_predictions(args.pred) if args.pred else {}
    manifest = []
    for split in args.gt:
        index = read_index(split)
        picks = [index[i] for i in np.linspace(0, len(index)-1, min(args.videos, len(index))).astype(int)]
        for k, row in enumerate(picks):
            video = prompted_view(read_video(Path(split)/row['path']))
            if video is None:
                continue
            dataset = f'{video.meta["dataset"]}_{video.meta["split"]}'
            out = args.out/dataset
            out.mkdir(parents=True, exist_ok=True)
            aligned = align(predictions[video.video_id], video) if video.video_id in predictions else None
            rows = pick_rows(video, args.frames, aligned)
            sheet = V.contact_sheet(video, rows, root=args.root, tile_height=300, aligned=aligned)
            cv2.imwrite(str(out/f'{video.video_id}_sheet.jpg'), sheet[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 82])
            item = dict(dataset=dataset, video_id=video.video_id, sheet=f'{dataset}/{video.video_id}_sheet.jpg',
                        frames=[int(video.arrays['frame_index'][r]) for r in rows], tracks=video.num_tracks,
                        num_frames=video.num_frames, depth=bool(video.meta['modalities'].get('depth')),
                        gt_quality=video.meta['gt_quality'], with_prediction=aligned is not None)
            if k < args.gif_videos:
                pool = (np.flatnonzero(predicted_counts(video, aligned) > 0) if aligned is not None
                        else np.arange(video.num_frames))
                gif_rows = [int(r) for r in pool[::max(1, len(pool)//args.gif_frames)][:args.gif_frames]]
                gif(video, out/f'{video.video_id}.gif', gif_rows, aligned, args.root)
                item['gif'] = f'{dataset}/{video.video_id}.gif'
            manifest.append(item)
            print(json.dumps(item), flush=True)
    path = args.out/'manifest.json'
    old = json.loads(path.read_text()) if path.exists() else []
    keep = [m for m in old if (m['dataset'], m['video_id']) not in {(n['dataset'], n['video_id']) for n in manifest}]
    path.write_text(json.dumps(keep + manifest, indent=1))


if __name__ == '__main__':
    main()
