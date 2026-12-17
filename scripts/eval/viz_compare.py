"""Side-by-side comparison of two models' WT3D predictions: per video a sheet (rows = 3 frames:
[old overlay | new overlay | BEV]) and a real-time H.264 video (consecutive predicted frames,
each shown for its true time gap: the ~2 FPS eval grid). Image panels: GT in track colour, prediction white (grey = held from the track's previous grid frame). BEV: GT colour, new white, old orange.
Videos are evenly spaced among those both models predicted. Between a track's own grid frames its
last prediction is held (see hold()), so multi-prompt videos do not blink.

    python scripts/eval/viz_compare.py OUT --new RUN/video_eval/epoch_1/pred \
        --old sav/heldout=OLD/sav_heldout/pred --old hoi4d/val=OLD/hoi4d_val/pred [--videos 3]
"""
import argparse, copy, json, os, sys
from pathlib import Path
import cv2, numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from wilddet3d.eval.track3d import visualize as V
from wilddet3d.eval.track3d.predictions import align, read_predictions
from wilddet3d.wt3d.frames import load_frames
from wilddet3d.wt3d.schema import ABSENT, PRESENT, prompted_view, read_index, read_video
from wilddet3d.eval.track3d.visualize import box_ops as B

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('out', type=Path)
ap.add_argument('--new', required=True, help='prediction directory of the new model (all splits)')
ap.add_argument('--old', action='append', required=True, help='SPLIT=prediction directory of the old model')
ap.add_argument('--new-label', default='S2 epoch 1'); ap.add_argument('--old-label', default='V2 step-20000')
ap.add_argument('--root', default=os.environ.get('WT3D_ROOT') or os.path.join(os.environ.get('WT3D_WORKSPACE') or str(Path(__file__).resolve().parents[2]), 'data/wt3d'))
ap.add_argument('--videos', type=int, default=3)
ap.add_argument('--max-tracks', type=int, default=10, help='per video, draw only the N tracks present in the most animated frames (fixed for the whole video)')
ap.add_argument('--always-visible', action='store_true', help='only videos/tracks never absent after their prompt (scripts/eval/score_always_visible.py)')
ap.add_argument('--trail', type=int, default=1, help='BEV: frames of centre history drawn as dots (1 = current boxes only)')
args = ap.parse_args()
WT = Path(args.root)/'wt3d_v1'; OUT = args.out; N = args.videos
SPLITS = [tuple(o.split('=', 1)) for o in args.old]
H = 360
s2_all = read_predictions(args.new)
if args.always_visible:
    from score_always_visible import always_visible
    AV = {}
    for split, _ in SPLITS:
        for r in read_index(str(WT/split)):
            if r['video_id'] in s2_all:
                v = prompted_view(read_video(WT/split/r['path']))
                if v is not None and always_visible(v):
                    AV.setdefault(split, set()).add(r['video_id'])


def hold(al, video):
    """Each track is predicted only on its own grid (its prompt frame + k*stride); in between, the
    prediction file holds score 0. Videos whose tracks have different prompt frames then blink when the
    union of grids is drawn. Carry every track's last grid prediction forward until its next grid frame."""
    from wilddet3d.wt3d.protocol import video_frame_stride
    stride, out = video_frame_stride(video), copy.deepcopy(al)
    rows = {int(f): i for i, f in enumerate(video.arrays['frame_index'])}
    for j, t in enumerate(video.meta['tracks']):
        p0 = rows[int(t['prompt']['frame_index'])]
        for r in range(p0 + 1, video.num_frames):
            if (r - p0) % stride:
                src = r - (r - p0) % stride
                for name in ('score', 'has_box3d', 'center_cam', 'dimensions', 'R_cam', 'bbox2D'):
                    getattr(out, name)[r, j] = getattr(al, name)[src, j]
    return out


def write_mp4(path, frames, reps, fps=10):
    """H.264 (yuv420p, even size, faststart) so browsers play it inline without palette artefacts."""
    import av
    h, w = frames[0].shape[:2]; h2, w2 = h + h % 2, w + w % 2
    with av.open(str(path), 'w', options={'movflags': '+faststart'}) as box:
        st = box.add_stream('libx264', rate=fps); st.width, st.height, st.pix_fmt = w2, h2, 'yuv420p'
        st.options = {'crf': '20', 'preset': 'medium'}
        for f, n in zip(frames, reps):
            f = np.pad(f, ((0, h2 - f.shape[0]), (0, w2 - f.shape[1]), (0, 0)))
            for _ in range(n):
                for pkt in st.encode(av.VideoFrame.from_ndarray(np.ascontiguousarray(f), format='rgb24')):
                    box.mux(pkt)
        for pkt in st.encode():
            box.mux(pkt)


def label(img, text, color):
    cv2.rectangle(img, (0, img.shape[0]-30), (img.shape[1], img.shape[0]), (0, 0, 0), -1)
    cv2.putText(img, text, (8, img.shape[0]-9), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)
    return img


def bev(video, rows, s2, v2, size=H):
    a = video.arrays
    canvas = np.full((size, size, 3), 24, np.uint8)
    valid = a['valid3D'][rows] & (a['presence'][rows] != ABSENT)
    sel = np.zeros(valid.shape[1], bool); sel[COLS] = True
    zs, xs = a['center_cam'][rows][..., 2][valid & sel], a['center_cam'][rows][..., 0][valid & sel]
    far = float(np.percentile(zs, 95)) if len(zs) else 10.; side = float(np.percentile(np.abs(xs), 95)) if len(xs) else 5.
    ext = max(far*1.25, side*2.5, 1.0)
    px = lambda x, z: (int(size/2 + x/ext*size), int(size - z/ext*size))
    cv2.line(canvas, px(0, 0), px(-ext, ext), (90, 90, 90), 1); cv2.line(canvas, px(0, 0), px(ext, ext), (90, 90, 90), 1)
    def hull(c, r, d, R):
        return cv2.convexHull(np.array([px(x, z) for x, _, z in B.corners(c, d, R)], np.int32))
    for i, row in enumerate(rows):
        last = i == len(rows)-1
        for j in COLS:
            col = V.track_color(video.meta['tracks'][j]['track_id'])
            if valid[i, j]:
                if last: cv2.polylines(canvas, [hull(a['center_cam'][row, j], 0, a['dimensions'][row, j], a['R_cam'][row, j])], True, col, 2, cv2.LINE_AA)
                else: cv2.circle(canvas, px(a['center_cam'][row, j][0], a['center_cam'][row, j][2]), 1, col, -1)
            for al, pc in ((v2, (255, 150, 40)), (s2, (255, 255, 255))):
                if al is None or not (al.has_box3d[row, j] and al.score[row, j] >= .5):
                    continue
                if last: cv2.polylines(canvas, [hull(al.center_cam[row, j], 0, al.dimensions[row, j], al.R_cam[row, j])], True, pc, 1, cv2.LINE_AA)
                else: cv2.circle(canvas, px(al.center_cam[row, j][0], al.center_cam[row, j][2]), 1, pc, -1)
    V.put_text(canvas, f'BEV {ext:.1f} m  GT=colour new=white old=orange', (6, 18), scale=0.42)
    return canvas


def shown(al, video, row):
    p = V.predictions_at(al, video, row) or {}
    keep = {video.track_ids[j] for j in COLS}
    return {t: b for t, b in p.items() if t in keep}


def panel(video, row, image, held, raw):
    """Selected present GT tracks (track colour, thick, labelled) + predictions: fresh (made at this frame)
    white, held from the track's previous grid frame grey. No 2D boxes, no unknown-presence GT."""
    a = video.arrays
    out = np.ascontiguousarray(image.copy())
    K, th = video.K(row), max(2, int(round(out.shape[1]/450)))
    for j in COLS:
        if not a['valid3D'][row, j]:
            continue
        t = video.meta['tracks'][j]
        V.draw_box3d(out, a['center_cam'][row, j], a['dimensions'][row, j], a['R_cam'][row, j], K,
                     V.track_color(t['track_id']), th + 1)
    fresh, old = shown(raw, video, row), shown(held, video, row)
    for tid, b in old.items():
        if tid not in fresh:
            V.draw_box3d(out, b['center_cam'], b['dimensions'], b['R_cam'], K, (140, 140, 140), th)
    for tid, b in fresh.items():
        V.draw_box3d(out, b['center_cam'], b['dimensions'], b['R_cam'], K, (255, 255, 255), th)
    for j in COLS:          # labels last, above the projected GT box
        t, pb = video.meta['tracks'][j], a['bbox2D_proj'][row, j]
        if a['valid3D'][row, j] and pb[2] > pb[0]:
            V.put_text(out, f"{t['track_id']} {t.get('category_name') or ''}", (pb[0] + 2, max(14, pb[1] - 4)),
                       V.track_color(t['track_id']), scale=max(0.45, out.shape[1]/1800))
    V.put_text(out, f"{video.meta['video_id']}  t={a['timestamp_s'][row]:.1f}s", (8, 22))
    return out


def columns_for(video, rows):
    """Fixed per video: the N tracks present (with a 3D box) in the most of ``rows``; ties -> larger mean 2D box."""
    a = video.arrays
    allowed = set(always_visible(video)) if args.always_visible else set(range(video.num_tracks))
    present = ((a['presence'] == PRESENT) & a['valid3D'])[rows]
    box = a['bbox2D_proj'][rows]
    area = (np.clip(box[..., 2]-box[..., 0], 0, None) * np.clip(box[..., 3]-box[..., 1], 0, None) * present).sum(0)
    order = np.lexsort((-area, -present.sum(0)))
    return [int(j) for j in order if j in allowed and present[:, j].any()][:args.max_tracks]


def composite(video, row, image, s2, v2):
    hist = list(range(0, row+1))[-args.trail:]
    a = V._fit(panel(video, row, image, v2, RAW[1]), H)
    b = V._fit(panel(video, row, image, s2, RAW[0]), H)
    return np.concatenate([label(a, args.old_label, (255, 150, 40)), label(b, args.new_label, (255, 255, 255)), bev(video, hist, s2, v2)], 1)


manifest = []
for split, v2dir in SPLITS:
    v2_all = read_predictions(str(v2dir))
    idx = [r for r in read_index(str(WT/split))]
    vids = []
    for r in idx:
        vid = r.get('video_id') or Path(r['path']).stem
        if vid in s2_all and vid in v2_all and (not args.always_visible or vid in AV.get(split, set())): vids.append(r)
    picks = [vids[i] for i in np.linspace(0, len(vids)-1, min(N, len(vids))).astype(int)]
    for r in picks:
        video = prompted_view(read_video(WT/split/r['path']))
        if video is None: continue
        raw = align(s2_all[video.video_id], video)
        n = ((video.arrays['presence'] == PRESENT) & raw.has_box3d & (raw.score >= .5)).sum(1)   # frames on some track's grid
        RAW = (raw, align(v2_all[video.video_id], video))
        s2, v2 = hold(raw, video), hold(RAW[1], video)
        pool = np.flatnonzero(n > 0) if (n > 0).any() else np.arange(video.num_frames)
        rows = sorted({int(pool[i]) for i in np.linspace(0, len(pool)-1, min(3, len(pool))).astype(int)})
        gif_rows = [int(x) for x in pool[:40]]   # consecutive predicted frames (~2 FPS grid), up to ~20 s
        ds = split.replace('/', '_'); (OUT/ds).mkdir(parents=True, exist_ok=True)
        need = sorted(set(rows) | set(gif_rows))
        COLS = columns_for(video, need)
        imgs = dict(zip(need, load_frames(video, need)))
        tiles = [composite(video, x, imgs[x], s2, v2) for x in rows]
        w = max(t.shape[1] for t in tiles); tiles = [np.pad(t, ((0, 0), (0, w-t.shape[1]), (0, 0))) for t in tiles]
        cv2.imwrite(str(OUT/ds/f'{video.video_id}_sheet.jpg'), np.concatenate(tiles, 0)[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 80])
        frames = [composite(video, x, imgs[x], s2, v2) for x in gif_rows]
        w = max(f.shape[1] for f in frames); frames = [np.pad(f, ((0, 0), (0, w-f.shape[1]), (0, 0))) for f in frames]
        # real time at 10 fps: each frame repeated until the next predicted frame's timestamp (last one 0.5 s)
        ts = video.arrays['timestamp_s'][gif_rows]
        reps = [max(1, int(round(d*10))) for d in np.diff(ts)] + [5]
        write_mp4(OUT/ds/f'{video.video_id}.mp4', frames, reps)
        item = dict(split=split, video_id=video.video_id, tracks=video.num_tracks, drawn_tracks=len(COLS), sheet=f'{ds}/{video.video_id}_sheet.jpg',
                    video=f'{ds}/{video.video_id}.mp4', category=[t.get('category_name') for t in video.meta['tracks']][:6])
        manifest.append(item); print(json.dumps(item), flush=True)
(OUT/'manifest.json').write_text(json.dumps(manifest, indent=1))
