"""Stream OakInk2 (HF kelvin34501/OakInk-v2, CC BY-SA 4.0) into a compact per-sequence store.

Source per sequence: ``data/<seq>.tar`` (4 views x N PNG 848x480, file name = frame id in the 120 Hz mocap
index, images every 4th mocap frame = 30 fps) and ``anno_preview/<seq>.pkl`` (per-image-frame K and world->camera
extrinsics for every view, object->world poses and MANO/SMPL-X params for every mocap frame).

Output ``<out>/<seq>/``:
- ``rgb_<view>.mp4`` for view in allocentric_top/left/right + egocentric: every released image, native 848x480
  (already <= 1008, never upscaled), libx264 CRF 18 yuv420p, 30 fps CFR, frame i = ``image_frame_ids[i]``.
- ``anno.npz``: ``image_frame_ids`` [N] (mocap index of each video frame), ``mocap_frame_ids`` [M],
  ``K_<view>`` [N,3,3], ``T_cam_from_world_<view>`` [N,4,4] (egocentric moves; allocentric are static),
  ``obj_ids`` [O], ``T_world_from_obj`` [O,M,4,4] (meters; mesh in ``_objects/<obj_id>/model.obj``, meters),
  ``mano_<key>`` [M,...] and ``smplx_<key>`` [M,...] (raw toolkit params; quaternion poses).
- ``meta.json``: views, serials, hw, frame counts, conventions, object names, task description file.
OakInk2 has no depth and no masks in this release.

    python export_oakink2_slim.py OUT SCRATCH [--workers 16] [--limit N] [--seqs ...]
"""
import argparse, json, os, pickle, shutil, subprocess, sys, tarfile, time, urllib.request
from multiprocessing import Pool

import numpy as np
import imageio_ffmpeg

REPO = 'https://huggingface.co/datasets/kelvin34501/OakInk-v2/resolve/main'
API = 'https://huggingface.co/api/datasets/kelvin34501/OakInk-v2/tree/main'
FF = imageio_ffmpeg.get_ffmpeg_exe()
VIEWS = ('allocentric_top', 'allocentric_left', 'allocentric_right', 'egocentric')
CRF, FPS = 18, 30
PRESET = 'veryfast'  # medium is ~7x slower; the first exported sequences were encoded with medium
MIN_FREE_GB = 800


def listing(sub):
    return {x['path'].split('/')[-1]: x['size'] for x in json.load(urllib.request.urlopen(f'{API}/{sub}'))}


def fetch(rel, dst, size):
    for _ in range(10):
        if os.path.exists(dst) and os.path.getsize(dst) == size:
            return
        if os.path.exists(dst) and os.path.getsize(dst) > size:
            os.remove(dst)
        subprocess.run(['curl', '-sL', '-C', '-', '--retry', '5', '-o', dst, f'{REPO}/{rel}'])
        time.sleep(1)
    raise IOError(f'{rel}: size {os.path.getsize(dst) if os.path.exists(dst) else 0} != {size}')


def video_frames(path):
    import av
    with av.open(path) as c:
        return sum(1 for p in c.demux(c.streams.video[0]) if p.size)


def stack(d, keys, cast=np.float64):
    return np.stack([np.asarray(d[k], cast) for k in keys])


def tensor_dict(frames, prefix):
    keys = list(frames[0].keys())
    return {f'{prefix}_{k}': np.stack([np.asarray(f[k]).reshape(np.asarray(f[k]).shape[1:]) for f in frames]).astype(np.float32)
            for k in keys}


def export(args):
    seq, sizes, out, scratch = args
    dst = os.path.join(out, seq)
    if os.path.exists(os.path.join(dst, '.done')):
        return dict(seq=seq, skipped=True)
    while shutil.disk_usage(out).free / 1e9 < MIN_FREE_GB:
        time.sleep(600)
    t0 = time.time()
    work = os.path.join(scratch, seq)
    os.makedirs(work, exist_ok=True)
    try:
        tar_p, pkl_p = os.path.join(work, 'rgb.tar'), os.path.join(work, 'anno.pkl')
        fetch(f'data/{seq}.tar', tar_p, sizes['tar'])
        fetch(f'anno_preview/{seq}.pkl', pkl_p, sizes['pkl'])
        with tarfile.open(tar_p) as t:
            t.extractall(work, filter='data')
        os.remove(tar_p)
        import torch  # noqa: F401  (the pickle holds torch tensors)
        a = pickle.load(open(pkl_p, 'rb'))
        serial = {v: k for k, v in a['cam_def'].items()}
        fids = list(a['frame_id_list'])
        mids = list(a['mocap_frame_id_list'])
        tmp = dst + '.tmp'
        shutil.rmtree(tmp, ignore_errors=True)
        os.makedirs(tmp)
        views = {}
        for v in VIEWS:
            src = os.path.join(work, seq, serial[v])
            names = sorted(os.listdir(src))
            if [int(n[:-4]) for n in names] != fids:
                raise ValueError(f'{v}: image files != frame_id_list')
            o = os.path.join(tmp, f'rgb_{v}.mp4')
            subprocess.run([FF, '-y', '-loglevel', 'error', '-framerate', str(FPS), '-pattern_type', 'glob',
                            '-i', os.path.join(src, '*.png'), '-c:v', 'libx264', '-preset', PRESET, '-crf', str(CRF),
                            '-pix_fmt', 'yuv420p', '-threads', '2', o], check=True)
            n = video_frames(o)
            if n != len(names):
                raise ValueError(f'{v}: encoded {n} frames, expected {len(names)}')
            import cv2
            h, w = cv2.imread(os.path.join(src, names[0])).shape[:2]
            views[v] = dict(serial=serial[v], hw=[h, w], source_hw=[h, w], scale_xy=[1.0, 1.0], video_frames=n)
        arr = dict(image_frame_ids=np.array(fids, np.int32), mocap_frame_ids=np.array(mids, np.int32),
                   obj_ids=np.array(a['obj_list']))
        for v in VIEWS:
            arr[f'K_{v}'] = stack(a['cam_intr'][v], fids)
            arr[f'T_cam_from_world_{v}'] = stack(a['cam_extr'][v], fids)
        arr['T_world_from_obj'] = np.stack([stack(a['obj_transf'][o], mids) for o in a['obj_list']]) \
            if a['obj_list'] else np.zeros((0, len(mids), 4, 4))
        arr.update(tensor_dict([a['raw_mano'][m] for m in mids], 'mano'))
        arr.update(tensor_dict([a['raw_smplx'][m] for m in mids], 'smplx'))
        np.savez_compressed(os.path.join(tmp, 'anno.npz'), **arr)
        meta = dict(seq=seq, dataset='OakInk2', source='HF kelvin34501/OakInk-v2 (data/*.tar + anno_preview/*.pkl)',
                    license='CC BY-SA 4.0', fps=FPS, mocap_hz=120, n_frames=len(fids), n_mocap_frames=len(mids),
                    views=views, objects=list(a['obj_list']), depth=None, masks=None,
                    video=dict(codec='h264', crf=CRF, preset=PRESET, resize='none (native 848x480)'),
                    conventions=dict(T_cam_from_world='world->camera, OpenCV camera (x right, y down, z forward), meters',
                                     T_world_from_obj='object->world, meters; object frame = mesh frame of _objects/<id>/model.obj',
                                     frame_ids='video frame i shows mocap frame image_frame_ids[i]; poses indexed by mocap_frame_ids',
                                     K='pixel-centre convention of the source (stored images are native, K unchanged)'),
                    task_description=f'../_program/program/desc_info/{seq}.json')
        with open(os.path.join(tmp, 'meta.json'), 'w') as f:
            json.dump(meta, f, indent=1)
        open(os.path.join(tmp, '.done'), 'w').close()
        shutil.rmtree(dst, ignore_errors=True)
        os.replace(tmp, dst)
        size = sum(os.path.getsize(os.path.join(dst, x)) for x in os.listdir(dst))
        return dict(seq=seq, frames=len(fids), objects=len(a['obj_list']), bytes=size, seconds=round(time.time() - t0, 1))
    finally:
        shutil.rmtree(work, ignore_errors=True)
        shutil.rmtree(dst + '.tmp', ignore_errors=True)


def safe(args):
    try:
        return export(args)
    except Exception as e:  # noqa: BLE001  (logged; rerun retries)
        return dict(seq=args[0], error=f'{type(e).__name__}: {e}'[:400])


def setup_shared(out, scratch):
    """Objects (deduped) and task programs, once."""
    if os.path.exists(os.path.join(out, '_objects', '.done')):
        return
    for name in ('object_repair', 'program', 'program_extension'):
        sizes = listing('')
        p = os.path.join(scratch, f'{name}.tar')
        fetch(f'{name}.tar', p, sizes[f'{name}.tar'])
        with tarfile.open(p) as t:
            t.extractall(os.path.join(scratch, 'shared'), filter='data')
        os.remove(p)
    sh = os.path.join(scratch, 'shared')
    shutil.rmtree(os.path.join(out, '_objects'), ignore_errors=True)
    shutil.copytree(os.path.join(sh, 'object_repair', 'align_ds'), os.path.join(out, '_objects'))
    shutil.copy(os.path.join(sh, 'object_repair', 'obj_desc.json'), os.path.join(out, '_objects', 'obj_desc.json'))
    shutil.rmtree(os.path.join(out, '_program'), ignore_errors=True)
    os.makedirs(os.path.join(out, '_program'))
    for name in ('program', 'program_extension'):
        shutil.copytree(os.path.join(sh, name), os.path.join(out, '_program', name))
    shutil.rmtree(sh)
    open(os.path.join(out, '_objects', '.done'), 'w').close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out'); ap.add_argument('scratch')
    ap.add_argument('--workers', type=int, default=16); ap.add_argument('--limit', type=int)
    ap.add_argument('--seqs', nargs='*'); ap.add_argument('--min-free-gb', type=float, default=800)
    a = ap.parse_args()
    global MIN_FREE_GB
    MIN_FREE_GB = a.min_free_gb
    os.makedirs(a.out, exist_ok=True); os.makedirs(a.scratch, exist_ok=True)
    setup_shared(a.out, a.scratch)
    tars, pkls = listing('data'), listing('anno_preview')
    seqs = sorted(n[:-4] for n in tars)
    if a.seqs:
        seqs = [s for s in seqs if s in set(a.seqs)]
    seqs = seqs[:a.limit]
    jobs = [(s, dict(tar=tars[s + '.tar'], pkl=pkls[s + '.pkl']), a.out, a.scratch) for s in seqs]
    log = open(os.path.join(a.out, '_progress.jsonl'), 'a')
    done = fail = 0
    with Pool(a.workers) as pool:
        for r in pool.imap_unordered(safe, jobs, chunksize=1):
            log.write(json.dumps(r) + '\n'); log.flush()
            done += 1; fail += 'error' in r
            print(json.dumps(r), flush=True)
    print(json.dumps(dict(done=done, failed=fail)))


if __name__ == '__main__':
    main()
