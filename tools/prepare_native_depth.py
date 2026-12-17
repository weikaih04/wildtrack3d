"""Build a WildDet center-pad patch cache from registered metric depth.

Each JSONL row: video_id, source_hw, units='camera_z_meters',
coordinate_space='original_display_pixels', frames=[{source_frame_index, depth_path}].
Input depths are per-frame FP32 .npy arrays, already scaled once into meters.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
from wilddet3d.data.native_depth_cache import FORMAT, pool_original_depth
from wilddet3d.data.native_preprocessing import centerpad_preprocessing


def build_cache(record, input_root, output_dir):
    video = record['video_id']
    if not isinstance(video, str) or not video or Path(video).name != video or video in ('.', '..'):
        raise ValueError('video_id must be one safe filename component')
    if record.get('units') != 'camera_z_meters' or record.get('coordinate_space') != 'original_display_pixels':
        raise ValueError('depth must already be metric and registered to original displayed RGB')
    spec = centerpad_preprocessing(record['source_hw'])
    frames, depths, coverage = [], [], []
    for row in record['frames']:
        frame = row['source_frame_index']
        if type(frame) is not int or frame < 0 or (frames and frame <= frames[-1]):
            raise ValueError('source indices must be nonnegative, ordered and unique')
        path = Path(input_root)/row['depth_path']
        value = np.load(path, allow_pickle=False, mmap_mode='r')
        d, c = pool_original_depth(value, spec['source_hw'], preprocessing=spec)
        frames.append(frame); depths.append(d); coverage.append(c)
    if not frames:
        raise ValueError('empty depth video')
    meta = dict(format=FORMAT, video_id=video, units='camera_z_meters', preprocessing=spec,
                resize='nearest_depth_and_validity_then_center_pad_invalid', pooling='valid_mean_14x14',
                source_record_sha256=hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest())
    destination = Path(output_dir)/f'{video}.npz'
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open('xb') as stream:
        np.savez_compressed(stream, meta_json=np.array(json.dumps(meta, sort_keys=True)),
                            source_frame_indices=np.asarray(frames, np.int64),
                            depth_patch=np.stack(depths), depth_coverage=np.stack(coverage))
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--input-root', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    for line in args.manifest.read_text().splitlines():
        if line.strip():
            record = json.loads(line)
            path = build_cache(record, args.input_root, args.output_dir)
            print(json.dumps(dict(video_id=record['video_id'], native_depth=path.name,
                                  native_depth_sha256=hashlib.sha256(path.read_bytes()).hexdigest())))


if __name__ == '__main__':
    main()
