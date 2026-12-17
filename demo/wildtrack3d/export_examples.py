"""Example clips for the WildTrack3D Gradio demo, cut from held-out WT3D evaluation splits.

Each example = <name>.mp4 (frames from the first prompt frame on, ~6 FPS, <= --max-frames) + <name>.json
(intrinsics K in original pixels, the first-frame prompt boxes and their class names, source video).

    python demo/wildtrack3d/export_examples.py --out demo/wildtrack3d/examples
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from wilddet3d.wt3d.frames import load_frames  # noqa: E402
from wilddet3d.wt3d.protocol import video_frame_stride  # noqa: E402
from wilddet3d.wt3d.schema import prompted_view, read_index, read_video  # noqa: E402

SPLITS = ('hoi4d/val', 'objectron/test', 'sav/heldout', 'waymo/val', 'arkitscenes/val', 'sailvos3d/heldout',
          'adt/heldout', 'embodiedscan/heldout', 'ca1m/val')


def write_mp4(path, frames, fps):
    import av
    with av.open(str(path), 'w') as container:
        stream = container.add_stream('libx264', rate=int(round(fps)))
        h, w = frames[0].shape[:2]
        stream.width, stream.height, stream.pix_fmt = w - w % 2, h - h % 2, 'yuv420p'
        stream.options = {'crf': '18'}
        for frame in frames:
            container.mux(stream.encode(av.VideoFrame.from_ndarray(np.ascontiguousarray(frame[:h - h % 2, :w - w % 2]))))
        container.mux(stream.encode())


def candidate(video, max_objects, min_frames):
    """(row, columns) of the frame row with the most prompts (<= max_objects largest), or None."""
    by_row = {}
    for c, t in enumerate(video.meta['tracks']):
        p = t['prompt']
        by_row.setdefault(video.row(p['frame_index']), []).append(c)
    if not by_row:
        return None
    row = max(by_row, key=lambda r: (len(by_row[r]), -r))
    if video.num_frames - row < min_frames:
        return None
    area = lambda c: np.prod(np.diff(np.asarray(video.meta['tracks'][c]['prompt']['bbox2D']).reshape(2, 2), axis=0))
    cols = sorted(by_row[row], key=area, reverse=True)[:max_objects]
    return row, sorted(cols)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--root', default=os.environ.get('WT3D_ROOT') or os.path.join(os.environ.get('WT3D_WORKSPACE') or str(Path(__file__).resolve().parents[2]), 'data/wt3d'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--splits', default=','.join(SPLITS))
    parser.add_argument('--per-split', type=int, default=2)
    parser.add_argument('--distinct-labels', action='store_true', help='one example per object class set')
    parser.add_argument('--max-frames', type=int, default=60)
    parser.add_argument('--max-objects', type=int, default=6)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for split in args.splits.split(','):
        directory = f'{args.root}/wt3d_v1/{split}'
        rows = read_index(directory)
        made, seen = 0, set()
        for k in np.linspace(0, len(rows) - 1, min(len(rows), 40)).round().astype(int):
            video = prompted_view(read_video(f'{directory}/{rows[k]["path"]}'))
            if video is None:
                continue
            stride = max(1, video_frame_stride(video) // 3)        # ~6 FPS (the eval rule is ~2 FPS)
            found = candidate(video, args.max_objects, 12*stride)
            if found is None:
                continue
            row, cols = found
            key = tuple(sorted(str(video.meta['tracks'][c].get('category_name')) for c in cols))
            if args.distinct_labels and key in seen:
                continue
            seen.add(key)
            sel = list(range(row, video.num_frames, stride))[:args.max_frames]
            ts = video.arrays['timestamp_s'][sel]
            fps = float(1/np.median(np.diff(ts))) if len(sel) > 1 else 6.
            frames = load_frames(video, sel, root=args.root)
            h, w = frames[0].shape[:2]
            name = video.video_id[:80]
            write_mp4(args.out/f'{name}.mp4', frames, fps)
            tracks = video.meta['tracks']
            boxes = [[float(v) for v in tracks[c]['prompt']['bbox2D']] for c in cols]
            labels = [str(tracks[c].get('category_name') or 'object') for c in cols]
            meta = dict(dataset=split, video_id=video.video_id, K=np.asarray(video.K(row), float).tolist(),
                        boxes=boxes, labels=labels, fps=round(fps, 3), frames=len(sel), height=h - h % 2,
                        width=w - w % 2, source_rows=[int(r) for r in sel])
            (args.out/f'{name}.json').write_text(json.dumps(meta, indent=1))
            print(split, name, len(sel), f'{fps:.1f}fps', len(cols), 'objects', labels, flush=True)
            made += 1
            if made >= args.per_split:
                break


if __name__ == '__main__':
    main()
