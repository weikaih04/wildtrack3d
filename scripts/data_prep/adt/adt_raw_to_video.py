"""Convert raw Aria Digital Twin (ADT) sequences into 6 FPS pinhole video + depth + instance masks + native 3D boxes.

Per sequence, streamed (download -> convert -> delete raw): main recording VRS (RGB), depth zip, segmentation zip
and main_groundtruth zip from the ADT CDN link file. Everything is read through the official
`projectaria_tools.projects.adt.AriaDigitalTwinDataProvider` (with-skeleton variants when present, so humans
appear in depth and masks as in the RGB).

Geometry follows ATEK's `undistort_to_linear_camera` + `rotate_image_cw90deg` exactly:
  linear camera = get_linear_camera_calibration(1408, 1408, fx_fisheye, T_device_camera), RGB undistorted with
  `distort_by_calibration` (bilinear), depth and masks with `distort_label_by_calibration` (nearest), all images
  rotated 90 deg clockwise; K / T_device_camera exported from `rotate_camera_calib_cw90deg(linear)`.
Frames: every 5th RGB frame of the 30 Hz stream (6 FPS). Depth / masks / boxes are queried at the RGB timestamp.

Output `<out>/<seq>/`:
  rgb.mp4           H.264 CRF 18, yuv420p, 1408x1408, constant 6 fps; decoded frame i == frames[i]
  depth.tar         <i:06d>.png  uint16 millimetres z-depth in the rotated linear camera, 0 = invalid
  seg.tar           <i:06d>.png  uint16 local instance index (0 = none) -> annotations.instances
  annotations.json  K, T_device_camera, instances (native ADT info: adt_id, name, prototype_name, category,
                    category_uid, motion_type, instance_type, rigidity_type, rotational_symmetry, aabb in the object
                    frame [xmin,xmax,ymin,ymax,zmin,zmax], T_world_object for static objects), and per frame:
                    timestamp_ns, source_frame_index (30 Hz), T_world_camera, dynamic_T_world_object {idx: 3x4},
                    visible {idx: [pixel_count, x0, y0, x1, y1]} from the instance mask, gt_valid; plus
                    gt_valid_range. ADT GT only covers the middle of each recording (~24 % of frames at the ends
                    have no GT): use only frames with gt_valid = true.
  T_camera_object = inv(T_world_camera) @ T_world_object; box corners = aabb corners in the object frame.

usage: python adt_raw_to_video.py --links ADT_download_urls.json --gt-dir <dir with *_main_groundtruth.zip>
                                  --out <dir> --tmp <scratch> [--procs 16] [--stride 5] [seq ...]
Needs projectaria-tools and PyAV (libx264). The link file is private and expires; never commit it.
"""
import argparse, io, json, os, shutil, subprocess, tarfile, time, traceback
from multiprocessing import Pool

import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
A = None
CRF = 18


def fetch(e, dst):
    size = int(e['file_size_bytes'])
    for _ in range(6):
        if os.path.exists(dst) and os.path.getsize(dst) > size:
            os.remove(dst)
        if not (os.path.exists(dst) and os.path.getsize(dst) == size):
            subprocess.run(['curl', '-sSfL', '--retry', '5', '-C', '-', '-o', dst, e['download_url']])
        if os.path.exists(dst) and os.path.getsize(dst) == size:
            return
    raise IOError(f'download failed: {os.path.basename(dst)}')


def m34(T):
    return np.round(np.asarray(T)[:3, :4], 6).tolist()


def add(tar, name, data):
    info = tarfile.TarInfo(name); info.size = len(data); tar.addfile(info, io.BytesIO(data))


def png(a):
    from PIL import Image
    buf = io.BytesIO(); Image.fromarray(a).save(buf, 'PNG'); return buf.getvalue()


def one(seq):
    import av
    from projectaria_tools.core import calibration
    from projectaria_tools.core.stream_id import StreamId
    from projectaria_tools.projects.adt import AriaDigitalTwinDataPathsProvider, AriaDigitalTwinDataProvider
    out = os.path.join(A.out, seq)
    if os.path.exists(os.path.join(out, '.ok')):
        return dict(seq=seq, status='exists')
    links = json.load(open(A.links))['sequences'][seq]
    tmp = os.path.join(A.tmp, seq); raw = os.path.join(tmp, seq)
    os.makedirs(raw, exist_ok=True); os.makedirs(out, exist_ok=True)
    t0 = time.time()
    try:
        fetch(links['main_vrs'], os.path.join(raw, 'video.vrs'))
        skel = None
        for g, base in (('depth', 'depth_images'), ('segmentation', 'segmentations')):
            z = os.path.join(tmp, f'{g}.zip'); fetch(links[g], z)
            names = subprocess.run(['unzip', '-Z1', z], capture_output=True, text=True).stdout.split()
            if skel is None:
                skel = f'{base}_with_skeleton.vrs' in names
            want = f'{base}_with_skeleton.vrs' if skel else f'{base}.vrs'
            subprocess.run(['unzip', '-o', '-q', z, want, '-d', raw], check=True); os.remove(z)
        subprocess.run(['unzip', '-o', '-q', os.path.join(A.gt_dir, links['main_groundtruth']['filename']), '-d', raw], check=True)
        p = AriaDigitalTwinDataProvider(AriaDigitalTwinDataPathsProvider(raw).get_datapaths(skel))
        rgb = StreamId('214-1')
        fis = p.get_aria_camera_calibration(rgb)
        lin = calibration.get_linear_camera_calibration(int(fis.get_image_size()[0]), int(fis.get_image_size()[1]),
                                                        float(fis.get_focal_lengths()[0]), 'linear_camera-rgb', fis.get_transform_device_camera())
        rot = calibration.rotate_camera_calib_cw90deg(lin)
        fx, fy = rot.get_focal_lengths(); cx, cy = rot.get_principal_point()
        K = [[float(fx), 0.0, float(cx)], [0.0, float(fy), float(cy)], [0.0, 0.0, 1.0]]
        T_dev_cam = rot.get_transform_device_camera().to_matrix()
        all_ts = list(p.get_aria_device_capture_timestamps_ns(rgb))
        sel = list(range(0, len(all_ts), A.stride))
        # instances: native info, local index 1..N
        ids = sorted(int(i) for i in p.get_instance_ids())
        idx = {iid: k + 1 for k, iid in enumerate(ids)}
        inst = {}
        for iid in ids:
            info = p.get_instance_info_by_id(iid)
            inst[idx[iid]] = dict(adt_id=iid, name=info.name, prototype_name=info.prototype_name, category=info.category,
                                  category_uid=int(info.category_uid), motion_type=str(info.motion_type).split('.')[-1],
                                  instance_type=str(info.instance_type).split('.')[-1], rigidity_type=str(info.rigidity_type).split('.')[-1],
                                  rotational_symmetry=str(info.rotational_symmetry))
        lut = None
        frames = []
        cont = av.open(os.path.join(out, 'rgb.mp4.tmp'), 'w', format='mp4')
        st = cont.add_stream('libx264', rate=round(30 / A.stride)); st.width = st.height = 1408
        st.pix_fmt = 'yuv420p'; st.options = {'crf': str(CRF), 'preset': 'slow', 'g': '12'}
        with tarfile.open(os.path.join(out, 'depth.tar.tmp'), 'w') as dt, tarfile.open(os.path.join(out, 'seg.tar.tmp'), 'w') as sg:
            for i, si in enumerate(sel):
                ts = int(all_ts[si])
                img = p.get_aria_image_by_timestamp_ns(ts, rgb).data().to_numpy_array()
                u = np.ascontiguousarray(np.rot90(calibration.distort_by_calibration(img, lin, fis), k=-1))
                for pkt in st.encode(av.VideoFrame.from_ndarray(u, format='rgb24')):
                    cont.mux(pkt)
                d = p.get_depth_image_by_timestamp_ns(ts, rgb)
                dep = np.ascontiguousarray(np.rot90(calibration.distort_label_by_calibration(d.data().to_numpy_array(), lin, fis), k=-1))
                add(dt, f'{i:06d}.png', png(dep.astype(np.uint16)))
                s = p.get_segmentation_image_by_timestamp_ns(ts, rgb)
                sraw = s.data().to_numpy_array().astype(np.uint64)
                uniq, inv = np.unique(sraw, return_inverse=True)
                loc = np.array([idx.get(int(v), 0) for v in uniq], dtype=np.uint16)[inv].reshape(sraw.shape)
                loc = np.ascontiguousarray(np.rot90(calibration.distort_label_by_calibration(loc, lin, fis), k=-1)).astype(np.uint16)
                add(sg, f'{i:06d}.png', png(loc))
                vis = {}
                for k in np.unique(loc):
                    if k == 0:
                        continue
                    ys, xs = np.nonzero(loc == k)
                    vis[int(k)] = [int(len(xs)), int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
                pose = p.get_aria_3d_pose_by_timestamp_ns(ts)
                T_wc = pose.data().transform_scene_device.to_matrix() @ T_dev_cam
                b3 = p.get_object_3d_boundingboxes_by_timestamp_ns(ts)
                dyn = {}
                if b3.is_valid():
                    for iid, bb in b3.data().items():
                        k = idx.get(int(iid))
                        if k is None:
                            continue
                        T = bb.transform_scene_object.to_matrix()
                        if 'aabb' not in inst[k]:
                            inst[k]['aabb'] = np.round(np.asarray(bb.aabb), 6).tolist()
                        if inst[k]['motion_type'] == 'STATIC':
                            inst[k].setdefault('T_world_object', m34(T))
                        else:
                            dyn[k] = m34(T)
                frames.append(dict(index=i, timestamp_ns=ts, source_frame_index=si, T_world_camera=m34(T_wc),
                                   pose_dt_ns=int(pose.dt_ns()), depth_dt_ns=int(d.dt_ns()), seg_dt_ns=int(s.dt_ns()),
                                   boxes_dt_ns=int(b3.dt_ns()) if b3.is_valid() else None,
                                   dynamic_T_world_object=dyn, visible=vis))
            for pkt in st.encode():
                cont.mux(pkt)
            cont.close()
        ann = dict(seq=seq, source='ADT raw (main_vrs + depth + segmentation + main_groundtruth)', skeleton_variant=skel,
                   fps=30 / A.stride, stride_30hz=A.stride, image_size=[1408, 1408], K=K, T_device_camera=m34(T_dev_cam),
                   undistortion='ATEK linear camera (fx = fisheye fx), rotated 90 deg cw', depth_units='uint16 mm z-depth',
                   codec=dict(name='libx264', crf=CRF, pix_fmt='yuv420p'), instances=inst, frames=frames)
        from add_gt_valid import mark  # GT covers only the middle of each recording
        mark(ann)
        json.dump(ann, open(os.path.join(out, 'annotations.json.tmp'), 'w'))
        with av.open(os.path.join(out, 'rgb.mp4.tmp')) as c:
            n = sum(1 for pkt in c.demux(video=0) if pkt.size)
        if n != len(frames):
            raise ValueError(f'mp4 has {n} packets for {len(frames)} frames')
        for f in ('rgb.mp4', 'depth.tar', 'seg.tar', 'annotations.json'):
            os.replace(os.path.join(out, f + '.tmp'), os.path.join(out, f))
        rec = dict(seq=seq, status='ok', frames=len(frames), source_frames=len(all_ts), instances=len(inst),
                   skeleton=skel, seconds=round(time.time() - t0, 1),
                   bytes=sum(os.path.getsize(os.path.join(out, f)) for f in ('rgb.mp4', 'depth.tar', 'seg.tar', 'annotations.json')))
        json.dump(rec, open(os.path.join(out, '.ok'), 'w'))
        return rec
    except Exception as e:
        return dict(seq=seq, status='failed', error=f'{type(e).__name__}: {e}'[:300], tb=traceback.format_exc()[-1000:])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def init(a):
    global A
    A = a


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--links', required=True); ap.add_argument('--gt-dir', required=True)
    ap.add_argument('--out', required=True); ap.add_argument('--tmp', required=True)
    ap.add_argument('--procs', type=int, default=16); ap.add_argument('--stride', type=int, default=5)
    ap.add_argument('seqs', nargs='*')
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); os.makedirs(a.tmp, exist_ok=True)
    seqs = a.seqs or sorted(json.load(open(a.links))['sequences'])
    with Pool(a.procs, initializer=init, initargs=(a,), maxtasksperchild=4) as p, open(os.path.join(a.out, 'progress.jsonl'), 'a') as log:
        for r in p.imap_unordered(one, seqs):
            log.write(json.dumps(r) + '\n'); log.flush(); print(json.dumps({k: v for k, v in r.items() if k != 'tb'}), flush=True)


if __name__ == '__main__':
    main()
