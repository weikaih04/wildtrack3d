"""Deterministic SA-V clips, manual visible boxes, and exact patch-cache joins.

No model targets are inferred from predictions, absent annotations, or nearest
depth frames. The default decoder counts presentation-order frames and records
their PTS; it intentionally favors verifiable indexing over unverified seeking.
"""
from collections import OrderedDict
from copy import deepcopy
from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from ..patch_depth_cache import transform_intrinsics
from ..sav_patch_video import SavPatchVideo, validate_intrinsics
from ..video_schema import VIDEO_SCHEMA_VERSION, validate_video_sample

from ..clip_ops import (PHOTOMETRIC_RECIPE, DecodedFrames, _camera_target, _integer, _mask_box, _sha256,
                        decode_video_frames, depth_dropout_mask, prepare_clip_images)


def _fingerprint(path):
    stat = Path(path).stat()
    return stat.st_ino, stat.st_size, stat.st_mtime_ns


def _manual_schedule(manual, source_fps):
    masks = manual.get('masklet', manual.get('masks'))
    if not isinstance(masks, list) or not masks:
        raise ValueError('manual annotations require a nonempty masklet frame list')
    nonempty = next((row for row in masks if row is not None), None)
    if not isinstance(nonempty, list) or not nonempty:
        raise ValueError('manual annotations contain no object columns')
    ids = manual.get('masklet_id', list(range(len(nonempty))))
    if not isinstance(ids, list) or len(ids) != len(nonempty):
        raise ValueError('manual object IDs/columns differ')
    ids = [_integer(i, 'manual object ID') for i in ids]
    if len(set(ids)) != len(ids) or any(row is not None and (not isinstance(row, list) or len(row) != len(ids)) for row in masks):
        raise ValueError('manual object columns must be stable and uniquely named')
    explicit = manual.get('source_frame_indices')
    if explicit is not None:
        if len(explicit) != len(masks):
            raise ValueError('manual source index count differs from annotation rows')
        indices = [_integer(i, 'manual source frame') for i in explicit]
    else:
        fps = manual.get('fps', 6)
        fps = fps[0] if isinstance(fps, list) and fps else fps
        ratio = Fraction(str(source_fps))/Fraction(str(fps))
        if ratio.denominator != 1 or ratio < 1:
            raise ValueError('manual/source FPS require an exact integer frame schedule')
        indices = [i*int(ratio) for i in range(len(masks))]
    if any(b <= a for a, b in zip(indices, indices[1:])):
        raise ValueError('manual source frames must increase strictly')
    return ids, {frame: masks[i] for i, frame in enumerate(indices)}, {frame: i for i, frame in enumerate(indices)}


class SavVideoDataset(Dataset):
    """One deterministic clip per frozen manifest row and sample occurrence.

    Rows require video_id/rgb/manual/container. Optional ``frame_indices`` fixes
    exact source frames for diagnostics. Optional hashes is a mapping using
    rgb/manual/container keys (or rgb_sha256/manual_sha256/container_sha256).
    Persistent-worker samplers should supply (index, epoch, occurrence), rather
    than relying on mutable worker RNG or a parent-only set_epoch invocation.
    """
    accepts_occurrence_index = True

    def __init__(self, manifest, rgb_root, cache_root, clip_length=8, max_objects=16,
                 seed=20260915, random_start=True, depth_dropout=False,
                 cache_bytes=64*1024*1024, decoder=None, photometric=False,
                 sampling_fps=None, require_3d=False):
        if clip_length < 1 or (max_objects is not None and max_objects < 1) or cache_bytes < 0:
            raise ValueError('invalid clip/object/cache limits')
        if sampling_fps is not None and (not np.isfinite(sampling_fps) or sampling_fps <= 0):
            raise ValueError('sampling_fps must be finite and positive')
        self.sampling_fps = None if sampling_fps is None else float(sampling_fps)
        if isinstance(manifest, (str, Path)):
            payload = Path(manifest).read_bytes()
            self.records = [json.loads(line) for line in payload.splitlines() if line.strip()]
        else:
            payload = json.dumps(list(manifest), sort_keys=True, separators=(',', ':')).encode()
            self.records = json.loads(payload)
        self.manifest_sha256 = hashlib.sha256(payload).hexdigest()
        if not self.records or any(not all(key in r for key in ('video_id', 'rgb', 'manual', 'container')) for r in self.records):
            raise ValueError('manifest requires video_id/rgb/manual/container per row')
        if len({r['video_id'] for r in self.records}) != len(self.records):
            raise ValueError('manifest video IDs must be unique')
        self.rgb_root, self.cache_root = Path(rgb_root), Path(cache_root)
        self.clip_length, self.max_objects = int(clip_length), max_objects
        self.seed, self.epoch = int(seed), 0
        # Track only objects with a 3D annotation at the prompt frame (2D-only masklets are skipped).
        self.require_3d = bool(require_3d)
        self.random_start, self.depth_dropout = bool(random_start), bool(depth_dropout)
        self.photometric = bool(photometric)
        self.cache_bytes = int(cache_bytes)
        self.decoder = decoder or decode_video_frames
        self._cache, self._cache_size, self._pid = OrderedDict(), 0, os.getpid()

    def __len__(self):
        return len(self.records)

    def set_epoch(self, epoch):
        self.epoch = _integer(epoch, 'epoch')

    def __getstate__(self):
        state = self.__dict__.copy()
        state.update(_cache=OrderedDict(), _cache_size=0, _pid=None)
        return state

    def _load(self, index):
        if self._pid != os.getpid():
            self._cache, self._cache_size, self._pid = OrderedDict(), 0, os.getpid()
        record = self.records[index]
        paths = {'rgb': self.rgb_root/record['rgb'], 'manual': self.rgb_root/record['manual'],
                 'container': self.cache_root/record['container']}
        fingerprints = {k: _fingerprint(p) for k, p in paths.items()}
        if index in self._cache:
            cached = self._cache.pop(index)
            if fingerprints != cached[0]:
                raise ValueError('frozen video inputs changed after loading')
            self._cache[index] = cached
            return (*cached[2:], paths)
        hashes = record.get('hashes', {})
        for key, path in paths.items():
            expected = hashes.get(key, record.get(f'{key}_sha256', record.get('sha256') if key == 'container' else None))
            if expected is not None and _sha256(path) != expected:
                raise ValueError(f'{key} checksum differs from frozen manifest')
        reader = SavPatchVideo(paths['container'])
        if reader.contract.get('video_id', record['video_id']) != record['video_id']:
            raise ValueError('cache/manifest video identity mismatch')
        manual_bytes = paths['manual'].read_bytes()
        manual = json.loads(manual_bytes)
        if manual.get('video_id', record['video_id']) != record['video_id']:
            raise ValueError('manual/manifest video identity mismatch')
        for key, expected in [('video_height', reader.rgb_spec['source_hw'][0]), ('video_width', reader.rgb_spec['source_hw'][1])]:
            if key in manual and manual[key] != expected:
                raise ValueError('manual/source video dimensions differ')
        source_fps = reader.contract.get('source_fps')
        if source_fps is None or not np.isfinite(source_fps) or source_fps <= 0:
            raise ValueError('cache requires a positive source_fps for manual schedule')
        ids, schedule, annotation_slots = _manual_schedule(manual, source_fps)
        source_count = reader.geometry_meta.get('source_frame_count_at_24fps', manual.get('video_frame_count'))
        if source_count is not None and max(schedule) >= source_count:
            raise ValueError('manual annotation lies outside source video')
        rows, cameras = {}, {}
        for row in reader.annotations():
            frame = _integer(row['frame'], '3D source frame')
            obj = _integer(row['masklet_id'], '3D object ID')
            if row['video_id'] != record['video_id'] or obj not in ids or (source_count is not None and frame >= source_count):
                raise ValueError('3D record identity/frame differs from manual/source')
            if (frame, obj) in rows:
                raise ValueError('duplicate 3D object/frame record')
            rows[frame, obj] = row
            if row.get('intrinsics') is not None:
                if row.get('intrinsics_coordinate_space') != 'saved_frame_pixels':
                    raise ValueError('JSON intrinsics require saved_frame_pixels')
                k = np.asarray(row['intrinsics'], np.float32)
                validate_intrinsics(k)
                if frame in cameras and not np.allclose(cameras[frame], k, rtol=1e-5, atol=1e-4):
                    raise ValueError('objects disagree about frame camera intrinsics')
                cameras[frame] = k
                slot = reader.slots.get(frame)
                if slot is not None and not np.allclose(k, reader.arrays['intrinsics_saved'][slot], rtol=1e-5, atol=1e-4):
                    raise ValueError('JSON/cache camera intrinsics disagree')
        loaded = (reader, ids, schedule, annotation_slots, rows, cameras)
        # Account conservatively for Python JSON objects as well as NumPy arrays.
        size = sum(a.nbytes for a in reader.arrays.values()) + 4*len(manual_bytes) + 4*sum(len(json.dumps(row)) for row in rows.values())
        if size <= self.cache_bytes:
            while self._cache and self._cache_size+size > self.cache_bytes:
                _, evicted = self._cache.popitem(last=False)
                self._cache_size -= evicted[1]
            self._cache[index] = (fingerprints, size, *loaded)
            self._cache_size += size
        return (*loaded, paths)

    def __getitem__(self, item):
        if isinstance(item, tuple):
            if len(item) != 3:
                raise ValueError('sample index tuple must be (index, epoch, occurrence)')
            index, epoch, occurrence = item
        else:
            index, epoch, occurrence = item, self.epoch, 0
        index, epoch, occurrence = (_integer(v, name) for v, name in zip((index, epoch, occurrence), ('index', 'epoch', 'occurrence')))
        record = self.records[index]
        entropy = hashlib.sha256(f'{self.seed}:{epoch}:{occurrence}:{record["video_id"]}'.encode()).digest()
        rng = np.random.default_rng(int.from_bytes(entropy[:8], 'little'))
        reader, all_ids, schedule, annotation_slots, rows, cameras, paths = self._load(index)
        available = [frame for frame, row in schedule.items() if row is not None]
        stride = None
        if self.sampling_fps is not None:
            ratio = Fraction(str(reader.contract['source_fps']))/Fraction(str(self.sampling_fps))
            if ratio.denominator != 1 or ratio < 1:
                raise ValueError('sampling_fps requires an exact integer source-frame stride')
            stride = int(ratio)
        fixed = record.get('frame_indices')
        if fixed is not None:
            frames = [_integer(f, 'fixed source frame') for f in fixed]
            if len(frames) != self.clip_length or any(f not in schedule for f in frames) or any(b <= a for a, b in zip(frames, frames[1:])):
                raise ValueError('fixed frame_indices must be ordered manual frames of clip_length')
            if stride is not None and any(b-a != stride for a, b in zip(frames, frames[1:])):
                raise ValueError('fixed frame_indices disagree with sampling_fps; regenerate the manifest')
            starts = [None]
        elif stride is not None:
            # Work in source-frame space: dropping missing annotation rows must
            # never silently compress time or substitute a neighbouring frame.
            available_set = set(available)
            starts = [f for f in available if all(f+i*stride in available_set for i in range(self.clip_length))]
            if not starts:
                raise ValueError('no annotated clip at requested sampling_fps and clip_length')
            if self.random_start:
                rng.shuffle(starts)
        else:
            if len(available) < self.clip_length:
                raise ValueError('video has fewer annotated frames than clip_length')
            starts = list(range(len(available)-self.clip_length+1))
            if self.random_start:
                rng.shuffle(starts)
        box_cache = {}
        def annotations_at(frame):
            if frame not in box_cache:
                row = schedule[frame]
                box_cache[frame] = [_mask_box(None if row is None else row[j], reader) for j in range(len(all_ids))]
            return box_cache[frame]
        for start in starts:
            if start is not None:
                frames = ([start+i*stride for i in range(self.clip_length)] if stride is not None
                          else available[start:start+self.clip_length])
            selected = [j for j, (_, known, visible) in enumerate(annotations_at(frames[0])) if known and visible
                        and (not self.require_3d or (frames[0], all_ids[j]) in rows)]
            if selected:
                break
        else:
            raise ValueError('no clip start has a visible object' + (' with a 3D annotation' if self.require_3d else '')
                             + ' after fixed spatial transforms')
        if self.max_objects is not None and len(selected) > self.max_objects:
            selected = sorted(rng.choice(selected, self.max_objects, replace=False).tolist())
        object_ids = [all_ids[j] for j in selected]
        decoded = self.decoder(paths['rgb'], frames, source_hw=reader.rgb_spec['source_hw'])
        if not isinstance(decoded, DecodedFrames) or not np.array_equal(decoded.source_frame_indices, frames) or len(decoded.images) != len(frames):
            raise ValueError('decoder must return exact source frame identities and timestamps')
        times = np.asarray(decoded.timestamps_s, dtype=np.float64)
        if times.shape != (len(frames),) or not np.isfinite(times).all() or np.any(times[1:] <= times[:-1]):
            raise ValueError('decoder timestamps must be finite and increasing')
        if self.sampling_fps is not None and not np.allclose(np.diff(times), 1/self.sampling_fps, rtol=0, atol=.002):
            raise ValueError('decoded timestamps disagree with sampling_fps (VFR requires timestamp-based sampling)')
        t, o = len(frames), len(selected)
        depth = torch.full((t, 1, 72, 72), -1., dtype=torch.float32)
        coverage = torch.zeros_like(depth)
        intrinsics = torch.eye(3, dtype=torch.float32).repeat(t, 1, 1)
        camera_valid = torch.zeros(t, dtype=torch.bool)
        box2d = torch.zeros(t, o, 4)
        known, visible = torch.zeros(t, o, dtype=torch.bool), torch.zeros(t, o, dtype=torch.bool)
        box3d = torch.tensor([0., 0., 1., 1., 1., 1., 1., 0., 0., 0.]).repeat(t, o, 1)
        components = torch.zeros(t, o, 4, dtype=torch.bool)
        measured = torch.zeros(t, o, dtype=torch.bool)
        segments = torch.full((t, o), -1, dtype=torch.int64)
        camera_source, depth_available = [], []
        for step, frame in enumerate(frames):
            observation = reader.observation(frame)
            depth_available.append(observation is not None and bool((observation['depth_coverage'] > 0).any()))
            if observation is not None:
                depth[step, 0] = torch.from_numpy(observation['depth_patch'].copy())
                coverage[step, 0] = torch.from_numpy(observation['depth_coverage'])
                intrinsics[step] = torch.from_numpy(observation['intrinsics'].copy())
                camera_valid[step] = True
                camera_source.append('exact_cache')
            elif frame in cameras:
                intrinsics[step] = torch.from_numpy(transform_intrinsics(cameras[frame], reader.contract['preprocessing']))
                camera_valid[step] = True
                source_rows = [r for (f, _), r in rows.items() if f == frame]
                interpolation = [r.get('smoother', {}).get('camera_pose_interpolated') for r in source_rows]
                camera_source.append('annotation_camera_interpolated' if interpolation and all(flag is True for flag in interpolation)
                                     else 'annotation_camera')
            else:
                camera_source.append('missing')
            frame_annotations = annotations_at(frame)
            for j, column in enumerate(selected):
                box, is_known, is_visible = frame_annotations[column]
                box2d[step, j] = torch.from_numpy(box)
                known[step, j], visible[step, j] = is_known, is_visible
                row = rows.get((frame, all_ids[column]))
                if row is None:
                    continue
                segment = _integer(row['segment_id'], 'segment ID')
                if not row['segment_start_frame'] <= frame <= row['segment_end_frame']:
                    raise ValueError('3D frame lies outside its declared segment')
                target, valid = _camera_target(row)
                box3d[step, j] = torch.from_numpy(target)
                components[step, j] = torch.from_numpy(valid) & camera_valid[step]
                segments[step, j] = segment
                flag = row.get('smoother', {}).get('has_measurement', row.get('has_measurement'))
                if type(flag) is not bool:
                    raise ValueError('3D record requires explicit has_measurement provenance')
                measured[step, j] = flag
        rotation_valid, rotation_policy = self._rotation_targets(index, all_ids, selected, frames, rows, box3d, components)
        drop, drop_mode = depth_dropout_mask(t, rng, self.depth_dropout)
        depth[drop], coverage[drop] = -1., 0.
        photometric_seed = int.from_bytes(entropy[8:16], 'little')
        sample = {'inputs': {
            'images': prepare_clip_images(decoded.images, reader, photometric=self.photometric, seed=photometric_seed),
            'initial_boxes': box2d[0].clone()/1008., 'depth_patches': depth, 'depth_coverage': coverage,
            'intrinsics': intrinsics, 'camera_valid': camera_valid, 'object_ids': object_ids,
            'source_frame_indices': torch.tensor(frames, dtype=torch.int64),
            'timestamps_s': torch.from_numpy(times.copy()), 'preprocessing': deepcopy(reader.contract['preprocessing'])},
            'targets': {'boxes2d_xyxy_px': box2d, 'box2d_valid': known & visible,
                        'visibility_known': known, 'visible': visible, 'boxes3d_cam': box3d,
                        'valid3d_components': components, 'has_measurement': measured, 'segment_id': segments,
                        'rotation_valid': rotation_valid},
            'meta': {'schema_version': VIDEO_SCHEMA_VERSION, 'video_id': record['video_id'],
                     'dataset': 'sa-v', 'manifest_sha256': self.manifest_sha256,
                     'sampling_fps': self.sampling_fps, 'source_frame_stride': stride,
                     'hashes': dict(record.get('hashes', {})), 'epoch': epoch, 'occurrence': occurrence,
                     'annotation_slots': [annotation_slots[f] for f in frames],
                     'all_manual_object_ids': list(all_ids), 'camera_source': camera_source,
                     'depth_available': depth_available, 'depth_dropout_mode': drop_mode,
                     'depth_dropped': drop.tolist(), 'decoder': decoded.metadata,
                     'photometric': {'enabled': self.photometric, 'seed': photometric_seed,
                                     'recipe': deepcopy(PHOTOMETRIC_RECIPE),
                                     'source': 'third_party/sam3/training/dataset/transforms.py',
                                     'input_domain': 'float_rgb_after_fixed_resize_before_normalization_and_padding'},
                     'depth_units': 'camera_z_meters', 'target_variant': 'smoothed_at_measurement',
                     'rotation_policy': rotation_policy,
                     'label_source': 'wilddet_depth_rescaled_rts_pseudo', 'world_frame_id': record['video_id'],
                     'source_to_saved_affine': reader.rgb_spec['source_to_saved_affine']}}
        return self.validate_sample(sample)

    def _rotation_targets(self, index, all_ids, selected, frames, rows, box3d, components):
        """Per-frame rotation validity, and for ``clip_start`` one k·90° per object per clip.

        ``per_frame`` (legacy) leaves targets untouched for the coder's per-frame fold.
        ``clip_start`` folds the clip's first valid frame with the unchanged coder rule
        and applies the same equivalence to every frame, keeping smoothed labels
        continuous; dense 24 fps checks gate the rotation loss (see rotation_continuity).
        """
        rotation_valid = components[..., 3].clone()
        policy = getattr(self, 'rotation_policy', 'per_frame')
        if policy == 'per_frame':
            return rotation_valid, 'per_frame'
        if policy != 'clip_start':
            raise ValueError(f'unknown rotation_policy {policy!r}')
        from ..rotation_continuity import (POLICY, apply_equivalence, clip_start_equivalence,
                                          dense_rotation_validity)
        cache = self.__dict__.setdefault('_dense_rotation_cache', {})
        for j, column in enumerate(selected):
            obj = all_ids[column]
            key = (index, obj)
            if key not in cache:
                dense = [(f, r['box_3d']['quat_wxyz']) for (f, o), r in rows.items()
                         if o == obj and r.get('box_3d', {}).get('quat_wxyz') is not None]
                cache[key] = dense_rotation_validity([f for f, _ in dense], [q for _, q in dense]) if dense else {}
                if len(cache) > 4096:
                    cache.pop(next(iter(cache)))
            for step, frame in enumerate(frames):
                if rotation_valid[step, j]:
                    rotation_valid[step, j] = cache[key].get(frame, True)
            anchors = [s for s in range(len(frames)) if components[s, j, 2] and components[s, j, 3]]
            if not anchors:
                continue
            first = box3d[anchors[0], j].double().numpy()
            k = clip_start_equivalence(first[6:], first[3:6])
            if k == 0:
                continue
            for step in range(len(frames)):
                quat, dims = apply_equivalence(box3d[step, j, 6:].double().numpy(), box3d[step, j, 3:6].double().numpy(), k)
                if components[step, j, 3]:
                    box3d[step, j, 6:] = torch.from_numpy(quat)
                if components[step, j, 2]:
                    box3d[step, j, 3:6] = torch.from_numpy(dims)
        return rotation_valid, POLICY

    def validate_sample(self, sample):
        return validate_video_sample(sample)


SavPatchVideoDataset = SavVideoDataset
