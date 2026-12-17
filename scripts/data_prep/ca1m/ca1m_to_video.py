"""Convert CA-1M per-capture WebDataset tars into a compact video layout for 3D box tracking.

For every capture `<video_id>` this writes `<out>/<split>/<video_id>/`:
  rgb_<k>.mp4      all `.wide/image.png` frames in timestamp order, H.264 (libx264, CRF 18, yuv420p,
                   constant 10 fps, GOP 20). CA-1M images are pre-rotated to the device orientation, so ~25%
                   of captures switch between 1024x768 and 768x1024; each run of constant size becomes its own
                   segment file. frames[i] carries `segment` (k) and `segment_frame` (decode index in that mp4);
                   `segments` lists {file, start, end, height, width} with frames[start:end].
  gt_depth.tar     `<i:06d>.png` = the FARO-rendered `.gt/depth.png` (uint16 millimetres, 512x384) of frame i.
  annotations.json {"video_id", "split", "fps_nominal": 10, "frames": [{"index", "timestamp", "K_rgb",
                   "K_gt", "K_depth", "RT", "T_gravity", "instances"}], "world_instances": [...]}
                   Use K_gt (= .gt/image/K) with the boxes and GT depth; K_rgb is ARKit's and differs.
                   Per-frame `instances` are clipped to the visible part and omit some in-view objects;
                   for tracking GT use world_instances + RT + depth-based visibility.
                   `instances` is the per-frame `.wide/instances.json` list (stable UUID `id` across frames),
                   copied verbatim; `world_instances` is `world.gt/instances.json`.
Dropped: the ARKit LiDAR depth (`.wide/depth.png`, 256x192) and its confidence map.

usage: python ca1m_to_video.py --src <ca1m root with train/ val/> --out <out root> [--shard i --num-shards n --procs p]
Re-running skips captures that already have a `.ok` marker.
"""
import argparse, io, json, os, tarfile
from multiprocessing import Pool

import av
import numpy as np
from PIL import Image

CRF, GOP, FPS = 18, 20, 10


def convert(job):
    src, out_dir = job
    ok = os.path.join(out_dir, '.ok')
    if os.path.exists(ok):
        return json.load(open(ok))
    os.makedirs(out_dir, exist_ok=True)
    with tarfile.open(src) as t:
        members = {m.name: m for m in t.getmembers() if m.isfile()}
        read = lambda name: t.extractfile(members[name]).read()
        vid = next(iter(members)).split('/')[0]
        stamps = sorted({n.split('/')[1].split('.')[0] for n in members if n.endswith('.wide/image.png')}, key=int)
        if not stamps:  # 4 official train tars contain only world.gt/instances.json and no frames
            rec = dict(video_id=vid, frames=0, segments=0, empty_source=True, bytes_in=os.path.getsize(src), bytes_out=0)
            json.dump(rec, open(ok, 'w'))
            return rec
        frames, segments, depth_written = [], [], 0
        tmp_depth = os.path.join(out_dir, 'gt_depth.tar.tmp')
        container = stream = None

        def close_segment():
            for pkt in stream.encode():
                container.mux(pkt)
            container.close()
            segments[-1]['end'] = len(frames)

        with tarfile.open(tmp_depth, 'w') as dtar:
            for i, ts in enumerate(stamps):
                p = f'{vid}/{ts}'
                rgb = np.asarray(Image.open(io.BytesIO(read(f'{p}.wide/image.png'))).convert('RGB'))
                if stream is None or rgb.shape[:2] != (stream.height, stream.width):
                    if stream is not None:
                        close_segment()
                    k = len(segments)
                    segments.append(dict(file=f'rgb_{k}.mp4', start=i, end=None, height=rgb.shape[0], width=rgb.shape[1]))
                    container = av.open(os.path.join(out_dir, f'rgb_{k}.mp4.tmp'), 'w', format='mp4')
                    stream = container.add_stream('libx264', rate=FPS)
                    stream.height, stream.width = rgb.shape[:2]
                    stream.pix_fmt = 'yuv420p'
                    stream.options = {'crf': str(CRF), 'preset': 'slow', 'g': str(GOP)}
                for pkt in stream.encode(av.VideoFrame.from_ndarray(rgb, format='rgb24')):
                    container.mux(pkt)
                rec = dict(index=i, timestamp=int(ts), segment=len(segments) - 1, segment_frame=i - segments[-1]['start'],
                           K_rgb=json.loads(read(f'{p}.wide/image/K.json')),
                           T_gravity=json.loads(read(f'{p}.wide/T_gravity.json')) if f'{p}.wide/T_gravity.json' in members else None,
                           instances=json.loads(read(f'{p}.wide/instances.json')) if f'{p}.wide/instances.json' in members else [])
                if f'{p}.gt/depth.png' in members:
                    data = read(f'{p}.gt/depth.png')
                    info = tarfile.TarInfo(f'{i:06d}.png'); info.size = len(data)
                    dtar.addfile(info, io.BytesIO(data)); depth_written += 1
                    rec['K_depth'] = json.loads(read(f'{p}.gt/depth/K.json'))
                    # intrinsics the boxes / GT depth are rendered with (K_rgb is ARKit's and differs)
                    rec['K_gt'] = json.loads(read(f'{p}.gt/image/K.json'))
                    rec['RT'] = json.loads(read(f'{p}.gt/RT.json'))
                    rec['has_gt_depth'] = True
                else:
                    rec['has_gt_depth'] = False
                    rec['K_gt'] = None
                frames.append(rec)
            close_segment()
        world = [n for n in members if n.endswith('world.gt/instances.json')]
        ann = dict(video_id=vid, split=os.path.basename(os.path.dirname(out_dir)), fps_nominal=FPS,
                   codec=dict(name='libx264', crf=CRF, gop=GOP, pix_fmt='yuv420p'), segments=segments, frames=frames,
                   world_instances=json.loads(read(world[0])) if world else None)
    # exactness check: every segment's packet count must equal its annotation frames
    for seg in segments:
        with av.open(os.path.join(out_dir, seg['file'] + '.tmp')) as c:
            n_dec = sum(1 for pkt in c.demux(video=0) if pkt.size)
        if n_dec != seg['end'] - seg['start']:
            raise ValueError(f"{src}: {seg['file']} has {n_dec} packets for {seg['end'] - seg['start']} frames")
    json.dump(ann, open(os.path.join(out_dir, 'annotations.json.tmp'), 'w'))
    names = [s['file'] for s in segments] + ['gt_depth.tar', 'annotations.json']
    for name in names:
        os.replace(os.path.join(out_dir, name + '.tmp'), os.path.join(out_dir, name))
    rec = dict(video_id=vid, frames=len(frames), segments=len(segments), gt_depth_frames=depth_written, bytes_in=os.path.getsize(src),
               bytes_out=sum(os.path.getsize(os.path.join(out_dir, n)) for n in names))
    json.dump(rec, open(ok, 'w'))
    return rec


def safe_convert(job):
    try:
        return convert(job)
    except Exception as e:
        err = dict(src=job[0], error=f'{type(e).__name__}: {e}'[:500], frames=0, bytes_in=0, bytes_out=0)
        os.makedirs(job[1], exist_ok=True); json.dump(err, open(os.path.join(job[1], '.failed'), 'w'))
        return err


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--src', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--shard', type=int, default=0); ap.add_argument('--num-shards', type=int, default=1)
    ap.add_argument('--procs', type=int, default=os.cpu_count())
    a = ap.parse_args()
    jobs = []
    for split in ('train', 'val'):
        d = os.path.join(a.src, split)
        for f in sorted(os.listdir(d)) if os.path.isdir(d) else []:
            if f.endswith('.tar'):
                jobs.append((os.path.join(d, f), os.path.join(a.out, split, f[:-4].split('-')[-1])))
    jobs = jobs[a.shard::a.num_shards]
    with Pool(a.procs) as p:
        recs = list(p.imap_unordered(safe_convert, jobs))
    print(json.dumps(dict(shard=a.shard, captures=len(recs), failed=sum('error' in r for r in recs), frames=sum(r['frames'] for r in recs),
                          gb_in=sum(r['bytes_in'] for r in recs) / 1e9, gb_out=sum(r['bytes_out'] for r in recs) / 1e9)))


if __name__ == '__main__':
    main()
