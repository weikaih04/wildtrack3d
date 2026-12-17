"""Mark which ADT video frames have ground truth.

ADT ground truth (depth, segmentation, 3D boxes, device pose) only covers the middle of each recording; the
provider's nearest-timestamp queries return data from seconds away for RGB frames outside that window
(measured over all 236 sequences: 17,461 frames at the start, 23,684 at the end, 829 inside; 23.9 % in total).
Adds `gt_valid` per frame (all four |dt| <= 2 ms) and `gt_valid_range` [first, last] per sequence to
annotations.json. Frames with gt_valid = false keep their RGB but their depth / masks / poses / visibility
must not be used. adt_raw_to_video.py writes the same fields for new conversions.
usage: python add_gt_valid.py <adt video root>
"""
import glob, json, os, sys

TOL_NS = 2_000_000
KEYS = ('depth_dt_ns', 'seg_dt_ns', 'boxes_dt_ns', 'pose_dt_ns')


def mark(ann):
    for f in ann['frames']:
        f['gt_valid'] = all(f.get(k) is not None and abs(f[k]) <= TOL_NS for k in KEYS)
    ok = [f['index'] for f in ann['frames'] if f['gt_valid']]
    ann['gt_valid_range'] = [ok[0], ok[-1]] if ok else None
    ann['gt_valid_frames'] = len(ok)
    return ann


if __name__ == '__main__':
    n = v = 0
    for p in sorted(glob.glob(os.path.join(sys.argv[1], '*', 'annotations.json'))):
        a = mark(json.load(open(p))); n += len(a['frames']); v += a['gt_valid_frames']
        json.dump(a, open(p + '.tmp', 'w')); os.replace(p + '.tmp', p)
    print(json.dumps(dict(frames=n, gt_valid=v, gt_invalid=n - v)))
