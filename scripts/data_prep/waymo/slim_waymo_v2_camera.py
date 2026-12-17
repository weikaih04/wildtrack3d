"""Slim Waymo v2 camera_image: keep FRONT / FRONT_LEFT / FRONT_RIGHT (camera_name 1-3) and every 2nd frame
(10 -> 5 Hz, even frame index within the segment). All other components are small and copied unchanged.

Expected input layout: <src>/{training,validation}/<component>/<segment>.parquet (Waymo Open Dataset v2).
We only keep camera + box components (camera_image, camera_box, camera_calibration, lidar_box,
camera_to_lidar_box_association, projected_lidar_box); raw lidar is not needed. Some mirrors contain nested
`<component>/<component>/_metadata` folders; they hold no segments and are ignored.
Tracks: `lidar_box.key.laser_object_id`; boxes are 7-DoF in the vehicle frame; per-frame vehicle pose is
`camera_image.[CameraImageComponent].pose.transform`; camera extrinsics/intrinsics in camera_calibration.
usage: python slim_waymo_v2_camera.py --src DIR --dst DIR [--procs 48]   (needs pyarrow)
"""
import argparse, glob, json, os, shutil
from multiprocessing import Pool
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

SRC = DST = None
CAMS = [1, 2, 3]


def one(args):
    global SRC, DST
    path, SRC, DST = args
    rel = os.path.relpath(path, SRC); dst = os.path.join(DST, rel)
    if os.path.exists(dst + '.ok'):
        return json.load(open(dst + '.ok'))
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if '/camera_image/' not in path:
        shutil.copyfile(path, dst + '.tmp')
        rec = dict(rel=rel, rows_in=None, rows_out=None)
    else:
        t = pq.read_table(path)
        ts = sorted(set(t.column('key.frame_timestamp_micros').to_pylist()))
        keep_ts = ts[::2]
        mask = pc.and_(pc.is_in(t.column('key.camera_name'), value_set=pa.array(CAMS, type=t.schema.field('key.camera_name').type)),
                       pc.is_in(t.column('key.frame_timestamp_micros'), value_set=pa.array(keep_ts, type=t.schema.field('key.frame_timestamp_micros').type)))
        out = t.filter(mask)
        pq.write_table(out, dst + '.tmp', compression='zstd')
        rec = dict(rel=rel, rows_in=t.num_rows, rows_out=out.num_rows, frames_in=len(ts), frames_out=len(keep_ts))
    os.replace(dst + '.tmp', dst)
    rec.update(bytes_in=os.path.getsize(path), bytes_out=os.path.getsize(dst))
    json.dump(rec, open(dst + '.ok', 'w'))
    return rec


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--src', required=True); ap.add_argument('--dst', required=True); ap.add_argument('--procs', type=int, default=48)
    a = ap.parse_args()
    files = sorted(glob.glob(f'{a.src}/*/*/*.parquet'))
    with Pool(a.procs) as p:
        recs = list(p.imap_unordered(one, [(f, a.src, a.dst) for f in files]))
    print(json.dumps(dict(files=len(recs), gb_in=sum(r['bytes_in'] for r in recs) / 1e9, gb_out=sum(r['bytes_out'] for r in recs) / 1e9,
                          cam_rows_out=sum(r['rows_out'] or 0 for r in recs))))


if __name__ == '__main__':
    main()
