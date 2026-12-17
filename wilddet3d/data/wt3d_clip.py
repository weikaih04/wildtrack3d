"""Training clips from WT3D-Video v1 splits, for every dataset (docs/WT3D_DATA.md §5).

Same sample contract, sampling and augmentation as ``NativeMaskVideoDataset`` (schema
``wildtrack_native_mask_clip_v2``): source-frame clips near ``sampling_fps`` (stride rule
``wt3d.protocol.frame_stride``, shared with benchmark prediction), objects
visible at the clip's first frame, WildDet center-pad geometry for RGB/masks/2D boxes/K,
the V2 depth cache, clip-start gravity axis naming (``rotation_continuity``), optional depth dropout, SAM photometry and
whole-clip horizontal flip. The v1 files are stored in original pixels; inputs and object boxes
come from ``wilddet3d.wt3d.model_inputs`` (the assembly the evaluation runner uses too), built on
the same functions as the SA-V loader; on SA-V the two loaders give identical samples
(tests/test_wt3d_clip.py).

Field mapping (v1 -> training target):

* 2D target box: the stored mask after the fixed resize (exactly as SA-V), else
  ``bbox2D_tight`` (or ``bbox2D_trunc``) mapped into the padded image.
  ``visibility_known = presence != -1``; ``visible`` = non-empty box after the resize.
* masks: decoded ``mask_rle`` aligned to 1008; ``mask_valid = visibility_known`` when the
  video stores masks, else False (no mask supervision).
* 3D: ``boxes3d_cam`` = [center, W L H, wxyz] from ``center_cam``/``dimensions``/``R_cam`` on
  frames with ``box3d_source != none`` (default box elsewhere); ``valid3d_components`` as
  stored, except center/depth off where the center is behind the camera (Z <= 0); ``has_measurement`` = measured or manual source; ``segment_id`` as stored, or 0
  (one segment per track) where a file leaves it at -1; ``rotation_valid`` as stored.
* cameras: ``K`` and ``camera_valid`` (default True).
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch
from torch.utils.data import Dataset

from .clip_contract import NATIVE_MASK_SCHEMA, original_mask, validate_native_mask_sample
from .clip_ops import PHOTOMETRIC_RECIPE, _integer, _sha256, depth_dropout_mask

DEFAULT_BOX3D = (0., 0., 1., 1., 1., 1., 1., 0., 0., 0.)
MEASURED_SOURCES = (1, 4)   # schema.SOURCE measured / manual


def parse_temporal(spec):
    """Temporal augmentation of training clips, or None (off).

    ``spec``: a dict (or ``'fps=1:0.15,2:0.4,3:0.15,6:0.3;jitter=0.3;jitter_range=0.5:1.5;reverse=0.5;until_epoch=10'``)
    - fps: per-clip target frame rates and weights (the protocol stride rule then picks the stored-frame stride; a
      video stored below a rate is sampled at its stored rate, a video too short uses the largest stride that fits);
    - jitter: probability of irregular gaps, each step = the regular step x U(jitter_range), at least one stored frame;
    - reverse: probability of playing the clip backwards (the gravity naming and the prompt are those of the clip's
      first frame, as for any clip);
    - until_epoch: augmentation in epochs < until_epoch (0-based), then plain sampling at ``sampling_fps``.
    """
    if spec is None or spec == '' or spec is False:
        return None
    if isinstance(spec, str):
        items = dict(part.split('=', 1) for part in spec.split(';') if part.strip())
        spec = {}
        if 'fps' in items:
            pairs = [p.split(':') for p in items['fps'].split(',')]
            spec['fps'] = {float(f): float(w) for f, w in pairs}
        for key in ('jitter', 'reverse'):
            if key in items:
                spec[key] = float(items[key])
        if 'jitter_range' in items:
            spec['jitter_range'] = tuple(float(x) for x in items['jitter_range'].split(':'))
        if 'until_epoch' in items:
            spec['until_epoch'] = int(items['until_epoch'])
    fps = spec.get('fps') or {}
    rates = np.array(sorted(fps), np.float64)
    weights = np.array([fps[r] for r in sorted(fps)], np.float64)
    if not len(rates) or np.any(rates <= 0) or np.any(weights < 0) or weights.sum() <= 0:
        raise ValueError('temporal augmentation needs positive frame rates with nonnegative weights')
    low, high = spec.get('jitter_range', (0.5, 1.5))
    out = dict(fps=rates, weights=weights / weights.sum(), jitter=float(spec.get('jitter', 0.0)),
               jitter_range=(float(low), float(high)), reverse=float(spec.get('reverse', 0.0)),
               until_epoch=int(spec.get('until_epoch', 1 << 30)))
    if not (0 <= out['jitter'] <= 1 and 0 <= out['reverse'] <= 1 and 0 < low <= high):
        raise ValueError('temporal augmentation: probabilities in [0, 1] and 0 < jitter_range low <= high')
    return out


class WT3DClipDataset(Dataset):
    """Clips from one or more WT3D-Video v1 split directories.

    ``splits``: split directories (each with ``index.jsonl``); paths inside the files resolve
    against ``root``. ``registry``: optional held-out registry (path or dict); any registered
    video makes construction fail. ``full_depth_root``: also load ``inputs['depth_full']``
    [T,1,1008,1008] FP32 metres (0 = invalid) from that ``wt3d_full_depth_logu16_v1`` store, with the
    same frames, padding, hflip and depth dropout as the 72x72 depth; clip starts whose frames all
    have a stored map are preferred (the store keeps a 2 fps grid of the training splits). Default
    None: the sample is unchanged. ``gravity_anchor`` (default True, ``rotation_policy='clip_start'``):
    each object's axes are named at its first clip frame by gravity (WildDet3D single-image label) and
    kept for the rest of the clip (``rotation_continuity``); False = the old stored-height-axis fold.
    ``check_axis_naming`` (default True): refuse HOI4D/ADT/SA-V files still relabelled per frame (the
    2026-10-11..10-23 conversions; ``gravity.check_axis_naming``).
    Remaining arguments mirror ``NativeMaskVideoDataset``.
    """
    accepts_occurrence_index = True

    def __init__(self, splits, root, clip_length=8, max_objects=16, seed=20260915, random_start=True,
                 depth_dropout=False, photometric=False, sampling_fps=None, require_3d=False,
                 rotation_policy='clip_start', hflip_probability=0.0, skip_invalid=False, use_depth=True,
                 verify_files=True, registry=None, cache_videos=64, full_depth_root=None, gravity_anchor=True,
                 check_axis_naming=True, occlusion=None, temporal=None):
        from wilddet3d.wt3d.schema import read_index
        if clip_length < 1 or (max_objects is not None and max_objects < 1):
            raise ValueError('invalid clip/object limits')
        if sampling_fps is not None and (not np.isfinite(sampling_fps) or sampling_fps <= 0):
            raise ValueError('sampling_fps must be finite and positive')
        if rotation_policy not in ('clip_start', 'per_frame'):
            raise ValueError(f'unknown rotation_policy {rotation_policy!r}')
        self.root = Path(root)
        self.records = []
        for split in ([splits] if isinstance(splits, (str, Path)) else splits):
            split = Path(split)
            for row in read_index(split):
                self.records.append(dict(row, path=str(split/row['path'])))
        if not self.records:
            raise ValueError('no videos in the given splits')
        if len({(r['dataset'], r['video_id']) for r in self.records}) != len(self.records):
            raise ValueError('video ids must be unique per dataset across the given splits')
        if registry is not None:
            self._check_registry(registry)
        self.manifest_sha256 = hashlib.sha256(json.dumps(
            [(r['dataset'], r['video_id'], r['sha256']) for r in self.records]).encode()).hexdigest()
        self.clip_length, self.max_objects = int(clip_length), max_objects
        self.seed, self.epoch = int(seed), 0
        self.random_start, self.depth_dropout, self.photometric = bool(random_start), bool(depth_dropout), bool(photometric)
        self.sampling_fps = None if sampling_fps is None else float(sampling_fps)
        self.require_3d, self.rotation_policy = bool(require_3d), rotation_policy
        self.hflip_probability = float(hflip_probability)
        self.skip_invalid, self.skipped = bool(skip_invalid), []
        self.use_depth, self.verify_files = bool(use_depth), bool(verify_files)
        self.cache_videos = int(cache_videos)
        self.full_depth_root = None if full_depth_root is None else str(full_depth_root)
        self.gravity_anchor, self.check_axis_naming = bool(gravity_anchor), bool(check_axis_naming)
        self._cache, self._verified, self._pid = {}, set(), os.getpid()
        from .occlusion import parse_spec
        self.occlusion = parse_spec(occlusion)   # synthetic partial occlusion of later frames (data/occlusion.py)
        self.temporal = parse_temporal(temporal)  # frame-rate / gap / time-reversal augmentation (None: off)

    def _check_registry(self, registry):
        from wilddet3d.wt3d import heldout as H
        reg = H.load_registry(registry) if isinstance(registry, (str, Path)) else registry
        leaks = [f"{r['dataset']}/{r['video_id']}" for r in self.records
                 if H.source_id(r['dataset'], r['video_id']) in H.excluded_ids(reg, r['dataset'])]
        if leaks:
            raise ValueError(f'{len(leaks)} training videos are held out by the registry, e.g. {leaks[:3]}')

    def __len__(self):
        return len(self.records)

    def set_epoch(self, epoch):
        self.epoch = _integer(epoch, 'epoch')

    def __getstate__(self):
        state = self.__dict__.copy()
        state.update(_cache={}, _verified=set(), _pid=None)
        return state

    # ------------------------------------------------------------------ loading
    def _video(self, index):
        from wilddet3d.wt3d.schema import read_video
        if self._pid != os.getpid():
            self._cache, self._verified, self._pid = {}, set(), os.getpid()
        if index in self._cache:
            return self._cache[index]
        record = self.records[index]
        path = Path(record['path'])
        if self.verify_files and _sha256(path) != record['sha256']:
            raise ValueError(f'{path} differs from its index sha256')
        video = read_video(path)
        if video.video_id != record['video_id']:
            raise ValueError('index/file video identity mismatch')
        if self.check_axis_naming:
            from wilddet3d.wt3d.gravity import check_axis_naming
            check_axis_naming(video.meta)
        if len(self._cache) >= self.cache_videos:
            self._cache.pop(next(iter(self._cache)))
        self._cache[index] = video
        return video

    def _cache_depth_frames(self, index, meta):
        """Source frames of the video's 72x72 depth cache with any coverage (set), or None without a cache.
        Clip-start preference only; ``frame_inputs`` still verifies the cache when it is read."""
        if self._pid != os.getpid():
            self._cache, self._verified, self._pid = {}, set(), os.getpid()
        depth_frames = self.__dict__.setdefault('_depth_frames', {})
        if depth_frames.get('_pid') != os.getpid():
            depth_frames.clear()
            depth_frames['_pid'] = os.getpid()
        if index not in depth_frames:
            info = meta['modalities'].get('depth')
            if not info:
                depth_frames[index] = None
            else:
                from wilddet3d.wt3d.depth import read_depth_cache
                from wilddet3d.wt3d.schema import resolve
                _, frames, _, coverage = read_depth_cache(resolve(info['path'], self.root))
                depth_frames[index] = set(np.asarray(frames)[coverage.reshape(len(frames), -1).max(1) > 0].tolist())
        return depth_frames[index]

    # ------------------------------------------------------------------ samples
    def __getitem__(self, item):
        if not self.skip_invalid:
            return self._build(item)
        index = item[0] if isinstance(item, tuple) else item
        rest = tuple(item[1:]) if isinstance(item, tuple) else ()
        for attempt in range(8):
            candidate = (index + attempt*7919) % len(self.records)
            try:
                return self._build((candidate, *rest) if rest else candidate)
            except (ValueError, OSError, RuntimeError) as error:
                record = dict(index=candidate, video_id=self.records[candidate]['video_id'],
                              error=f'{type(error).__name__}: {error}'[:300])
                self.skipped.append(record)
                print(f'[WT3DClipDataset] skipped sample {record}', file=sys.stderr, flush=True)
        raise RuntimeError('eight consecutive replacement samples failed')

    def _build(self, item):
        from wilddet3d.wt3d.model_inputs import frame_inputs, has_masks, object_box
        from wilddet3d.wt3d.protocol import frame_stride
        from .rotation_continuity import matrix_to_quat
        if isinstance(item, tuple):
            if len(item) != 3:
                raise ValueError('sample index tuple must be (index, epoch, occurrence)')
            index, epoch, occurrence = item
        else:
            index, epoch, occurrence = item, self.epoch, 0
        index, epoch, occurrence = (_integer(v, n) for v, n in zip((index, epoch, occurrence), ('index', 'epoch', 'occurrence')))
        record = self.records[index]
        video = self._video(index)
        a, meta = video.arrays, video.meta
        entropy = hashlib.sha256(f'{self.seed}:{epoch}:{occurrence}:{record["video_id"]}'.encode()).digest()
        rng = np.random.default_rng(int.from_bytes(entropy[:8], 'little'))
        all_ids = video.track_ids
        masks_stored = has_masks(video)
        frames_all = a['frame_index'].tolist()
        row_of = {f: r for r, f in enumerate(frames_all)}
        # Clip starts (same rule and RNG use as SavVideoDataset).
        # A source flagged ``whole_video_clip`` (FoundationPose two-view scenes, 2026-10-25) shorter than clip_length
        # is one clip of all its frames; every other video keeps clip_length.
        clip_length = self.clip_length
        if meta['source'].get('whole_video_clip') and len(frames_all) < clip_length:
            clip_length = len(frames_all)
        stride = None
        # Temporal augmentation (off by default; then no RNG draw happens and clips are identical to before):
        # a per-clip target frame rate, irregular gaps and time reversal (parse_temporal).
        aug = self.temporal if (self.temporal is not None and self.sampling_fps is not None
                                and epoch < self.temporal['until_epoch']) else None
        target_fps, gaps, reverse = self.sampling_fps, None, False
        if aug is not None:
            target_fps = float(rng.choice(aug['fps'], p=aug['weights']))
            jitter = rng.random() < aug['jitter']
            reverse = rng.random() < aug['reverse']
            jitter_u = rng.uniform(*aug['jitter_range'], size=max(0, clip_length - 1)) if jitter else None
        if self.sampling_fps is not None:
            # protocol.frame_stride: the stride rule shared with benchmark prediction (largest stored-frame
            # stride whose rate is >= sampling_fps); a video too short for clip_length frames at that
            # stride uses the largest stride that still fits one clip.
            rows, stride = frame_stride(meta['source'], frames_all, target_fps)
            if stride is None:      # irregular frame grid: sample stored frames
                rows = max(1, min(rows, (len(frames_all)-1)//max(1, clip_length-1)))
                row_step = rows
                starts = list(range(len(frames_all)-(clip_length-1)*rows)) if len(frames_all) >= clip_length else []
            else:
                grid, row_step, starts = stride // rows, None, []
                available = set(frames_all)
                while rows >= 1 and not starts:
                    stride = rows * grid
                    starts = [f for f in frames_all if all(f+i*stride in available for i in range(clip_length))]
                    rows -= 1
            if not starts:
                raise ValueError('no annotated clip of clip_length frames at any stride')
            stored_stride = row_step if row_step is not None else stride // grid
        else:
            if len(frames_all) < clip_length:
                raise ValueError('video has fewer annotated frames than clip_length')
            starts = list(range(len(frames_all)-clip_length+1))
            row_step = stored_stride = 1
        if aug is not None and jitter_u is not None:
            # irregular gaps: each step is the regular step in stored rows x U(jitter_range), at least 1 row; the
            # clip is then picked by stored row (starts become row indices)
            gaps = np.maximum(1, np.rint(stored_stride * jitter_u)).astype(int)
            offsets = np.concatenate([[0], np.cumsum(gaps)]).tolist()
            if offsets[-1] < len(frames_all):
                starts, row_step, stride = list(range(len(frames_all) - offsets[-1])), 'gaps', None
            else:
                gaps = None
        if self.random_start:
            rng.shuffle(starts)

        def clip_frames(start):
            if row_step == 'gaps':
                frames = [frames_all[start + k] for k in offsets]
            elif row_step is None:
                frames = [start+i*stride for i in range(clip_length)]
            else:
                frames = frames_all[start:start+(clip_length-1)*row_step+1:row_step]
            return frames[::-1] if reverse else frames
        if self.use_depth:
            # try clips with depth on every frame first, then the rest: the full-resolution store's frames when
            # it is read; else, only in videos without masks, the 72x72 cache's frames with coverage (the pose-video
            # stores keep depth on a 2 fps grid and there a mask-free view may start a clip off the grid; videos with
            # masks start on their mask frames anyway, and SA-V keeps its legacy-identical clip starts)
            stored = None
            if self.full_depth_root is not None:
                from wilddet3d.wt3d.full_depth import read_meta, video_dir
                stored = read_meta(video_dir(self.full_depth_root, meta['dataset'], meta['split'], record['video_id']))
                stored = set(stored['frames']) if stored else set()
            elif not masks_stored:
                stored = self._cache_depth_frames(index, meta)
            if stored is not None:
                covered = [s for s in starts if stored.issuperset(clip_frames(s))]
                starts = covered + [s for s in starts if not stored.issuperset(clip_frames(s))]
        geometry, boxes = None, {}

        def box(frame, column):
            nonlocal geometry
            if geometry is None:
                from wilddet3d.wt3d.model_inputs import FrameGeometry
                geometry = FrameGeometry(video.image_hw)
            if (frame, column) not in boxes:
                boxes[frame, column] = object_box(video, geometry, row_of[frame], column)
            return boxes[frame, column]
        # Objects visible at the clip's first frame (only the first frame needs every column).
        for start in starts:
            frames = clip_frames(start)
            first = row_of[frames[0]]
            selected = [j for j in range(len(all_ids)) if box(frames[0], j)[1] and box(frames[0], j)[2]
                        and (not self.require_3d or a['box3d_source'][first, j] != 0)]
            if selected:
                break
        else:
            raise ValueError('no clip start has a visible object' + (' with a 3D annotation' if self.require_3d else '')
                             + ' after fixed spatial transforms')
        if self.max_objects is not None and len(selected) > self.max_objects:
            selected = sorted(rng.choice(selected, self.max_objects, replace=False).tolist())
        object_ids = [int(all_ids[j]) for j in selected]
        rows = [row_of[f] for f in frames]
        t, o = len(frames), len(selected)
        photometric_seed = int.from_bytes(entropy[8:16], 'little')
        # Inputs: the shared assembly (same as the evaluation runner).
        inputs = frame_inputs(video, rows, self.root, use_depth=self.use_depth, verify_depth=self.verify_files,
                              verified=self._verified, photometric=self.photometric, seed=photometric_seed,
                              full_depth_root=self.full_depth_root)
        if reverse:     # played backwards: the clip's own clock runs forward from its (last-recorded) first frame
            stamps = inputs['timestamps_s']
            inputs["timestamps_s"] = stamps[-1] + (stamps[0] - stamps)
        times = inputs['timestamps_s'].numpy()
        if np.any(np.diff(times) <= 0):
            raise ValueError('timestamps must increase')
        camera_valid, depth, coverage = inputs['camera_valid'], inputs['depth_patches'], inputs['depth_coverage']
        depth_available = coverage.flatten(1).any(1).tolist()
        # Targets.
        box2d = torch.zeros(t, o, 4)
        known, visible = torch.zeros(t, o, dtype=torch.bool), torch.zeros(t, o, dtype=torch.bool)
        masks = torch.zeros(t, o, 1008, 1008, dtype=torch.bool)
        box3d = torch.tensor(DEFAULT_BOX3D).repeat(t, o, 1)
        components = torch.zeros(t, o, 4, dtype=torch.bool)
        measured = torch.zeros(t, o, dtype=torch.bool)
        segments = torch.full((t, o), -1, dtype=torch.int64)
        rotation_valid = torch.zeros(t, o, dtype=torch.bool)
        for step, (frame, r) in enumerate(zip(frames, rows)):
            for j, column in enumerate(selected):
                b, is_known, is_visible, rle = box(frame, column)
                box2d[step, j] = torch.from_numpy(np.asarray(b, np.float32))
                known[step, j], visible[step, j] = is_known, is_visible
                if rle is not None:
                    masks[step, j] = original_mask(rle, list(video.image_hw))
                source = int(a['box3d_source'][r, column])
                if source == 0:
                    continue
                center = a['center_cam'][r, column].astype(np.float64)
                w, h, l = a['dimensions'][r, column].astype(np.float64)
                quat = matrix_to_quat(a['R_cam'][r, column].astype(np.float64))
                box3d[step, j] = torch.tensor([*center, w, l, h, *quat], dtype=torch.float32)
                components[step, j] = torch.from_numpy(a['valid3D_components'][r, column].copy())
                if center[2] <= 0:          # center behind the camera (e.g. a Waymo truck alongside):
                    components[step, j, :2] = False     # no center/depth target; size/rotation/2D stay
                measured[step, j] = source in MEASURED_SOURCES
                segment = int(a['segment_id'][r, column])
                segments[step, j] = segment if segment >= 0 else 0
                rotation_valid[step, j] = bool(a['rotation_valid'][r, column])
        components &= camera_valid[:, None, None]
        rotation_valid &= components[..., 3]
        down = gravity_down(video, rows) if self.gravity_anchor else None
        if self.rotation_policy == 'clip_start':
            policy = self._fold_rotations(box3d, components, down, rotation_valid)
        else:
            rotation_valid = components[..., 3].clone()
            policy = self._gravity_per_frame(box3d, components, down)
        drop, drop_mode = depth_dropout_mask(t, rng, self.depth_dropout)
        depth[drop], coverage[drop] = -1., 0.
        if 'depth_full' in inputs:
            inputs['depth_full'][drop] = 0.
        occluded = []
        if self.occlusion is not None:
            from .occlusion import occlude_clip
            draw = hashlib.sha256(f'{self.seed}:{epoch}:{occurrence}:{record["video_id"]}:occlude'.encode()).digest()
            occluded = occlude_clip({'images': inputs['images'], 'depth_patches': depth, 'depth_coverage': coverage,
                                     'depth_full': inputs.get('depth_full')},
                                    {'boxes2d_xyxy_px': box2d, 'visible': visible, 'visibility_known': known,
                                     'masks': masks}, np.random.default_rng(int.from_bytes(draw[:8], 'little')),
                                    self.occlusion, masks_stored)
        mask_valid = known.clone() if masks_stored else torch.zeros_like(known)
        info = meta['modalities'].get('depth') if self.use_depth else None
        sample = {'inputs': {
            'images': inputs['images'], 'initial_boxes': box2d[0].clone()/1008., 'depth_patches': depth,
            'depth_coverage': coverage, 'intrinsics': inputs['intrinsics'], 'camera_valid': camera_valid,
            'object_ids': object_ids, 'source_frame_indices': inputs['source_frame_indices'],
            'timestamps_s': inputs['timestamps_s'], 'preprocessing': deepcopy(inputs['preprocessing']),
            **({'depth_full': inputs['depth_full']} if 'depth_full' in inputs else {})},
            'targets': {'boxes2d_xyxy_px': box2d, 'box2d_valid': known & visible,
                        'visibility_known': known, 'visible': visible, 'boxes3d_cam': box3d,
                        'valid3d_components': components, 'has_measurement': measured, 'segment_id': segments,
                        'rotation_valid': rotation_valid, 'masks': masks, 'mask_valid': mask_valid,
                        'mask_source': mask_valid.to(torch.int64)},
            'meta': {'schema_version': NATIVE_MASK_SCHEMA, 'video_id': record['video_id'],
                     'dataset': meta['dataset'], 'split': meta['split'], 'gt_quality': meta['gt_quality'],
                     'wt3d_file': record['path'], 'wt3d_sha256': record['sha256'],
                     'manifest_sha256': self.manifest_sha256,
                     'sampling_fps': self.sampling_fps, 'clip_fps': target_fps,
                     'time_reversed': bool(reverse), 'irregular_gaps': row_step == 'gaps', 'source_frame_stride': stride,
                     'stored_frame_stride': stored_stride,
                     'epoch': epoch, 'occurrence': occurrence, 'all_manual_object_ids': list(all_ids),
                     'depth_available': depth_available, 'depth_dropout_mode': drop_mode,
                     'depth_dropped': drop.tolist(), 'occluded': occluded, 'native_depth': None if not info else info['path'],
                     **({'depth_full_available': (inputs['depth_full_available'] & ~torch.from_numpy(drop)).tolist(),
                         'full_depth_root': self.full_depth_root} if 'depth_full' in inputs else {}),
                     'native_depth_sha256': None if not info else info.get('sha256'),
                     'photometric': {'enabled': self.photometric, 'seed': photometric_seed,
                                     'recipe': deepcopy(PHOTOMETRIC_RECIPE),
                                     'source': 'third_party/sam3/training/dataset/transforms.py',
                                     'input_domain': 'float_rgb_after_fixed_resize_before_normalization_and_padding'},
                     'depth_units': 'camera_z_meters', 'rotation_policy': policy,
                     'depth_input_policy': 'optional_original_frame_centerpad_cache',
                     'preprocessing_version': 'original_frame_wilddet_centerpad_v3',
                     'source_to_saved_affine': inputs['geometry'].rgb_spec['source_to_saved_affine']}}
        if self.hflip_probability:
            draw = hashlib.sha256(f'{self.seed}:{epoch}:{occurrence}:{record["video_id"]}:hflip'.encode()).digest()
            if int.from_bytes(draw[:8], 'little') / 2**64 < self.hflip_probability:
                from .video_flip import hflip_sample
                sample = hflip_sample(sample)
        return validate_native_mask_sample(sample)

    @staticmethod
    def _fold_rotations(box3d, components, down=None, rotation_valid=None):
        """Clip-start axis naming, one signed permutation G per object from its first frame with size+rotation.

        ``down`` [T, 3] (gravity in each camera, NaN where unknown) or None. With gravity at the anchor frame,
        G = ``gravity_anchor`` (the WildDet3D single-image label of that frame: height axis = the box axis
        closest to gravity, pointing down, then W <= L and the yaw fold); without it, the coder fold k*90 deg
        about the stored height axis. The same G is applied to every frame, so later frames follow the object.
        The anchor prefers frames with ``rotation_valid`` (a noisy first rotation must not rename the height
        axis of the whole clip); without any, the first frame with size+rotation. Returns the policy tag (``clip_start_gravity_v1`` only if every anchored object used gravity).
        """
        from .rotation_continuity import (EQUIVALENCES, GRAVITY_POLICY, POLICY, apply_axes, clip_start_equivalence,
                                          gravity_anchor)
        used_gravity, anchored = 0, 0
        for j in range(box3d.shape[1]):
            anchors = [s for s in range(box3d.shape[0]) if components[s, j, 2] and components[s, j, 3]]
            if rotation_valid is not None:
                anchors = [s for s in anchors if rotation_valid[s, j]] or anchors
            if not anchors:
                continue
            anchored += 1
            first = box3d[anchors[0], j].double().numpy()
            if down is not None and np.isfinite(down[anchors[0]]).all():
                G = gravity_anchor(first[6:], first[3:6], down[anchors[0]])
                used_gravity += 1
            else:
                G = EQUIVALENCES[clip_start_equivalence(first[6:], first[3:6])]
            if np.allclose(G, np.eye(3)):
                continue
            for step in range(box3d.shape[0]):
                quat, dims = apply_axes(box3d[step, j, 6:].double().numpy(), box3d[step, j, 3:6].double().numpy(), G)
                if components[step, j, 3]:
                    box3d[step, j, 6:] = torch.from_numpy(quat)
                if components[step, j, 2]:
                    box3d[step, j, 3:6] = torch.from_numpy(dims)
        return GRAVITY_POLICY if anchored and used_gravity == anchored else POLICY

    @staticmethod
    def _gravity_per_frame(box3d, components, down):
        """``rotation_policy='per_frame'``: every frame gets its own single-image label (gravity naming per
        frame; the coder folds W/L and yaw later). Stored tracks are object-fixed, so without this a tipped
        object would keep its height axis on the object. Returns the policy tag."""
        from .rotation_continuity import apply_axes, gravity_anchor
        if down is None:
            return 'per_frame'
        for step in range(box3d.shape[0]):
            if not np.isfinite(down[step]).all():
                continue
            for j in range(box3d.shape[1]):
                if not (components[step, j, 2] and components[step, j, 3]):
                    continue
                b = box3d[step, j].double().numpy()
                quat, dims = apply_axes(b[6:], b[3:6], gravity_anchor(b[6:], b[3:6], down[step]))
                box3d[step, j, 6:], box3d[step, j, 3:6] = torch.from_numpy(quat), torch.from_numpy(dims)
        return 'per_frame_gravity'


def gravity_down(video, rows):
    """Unit gravity (down) in the camera of each stored row [T, 3]; NaN rows without a finite pose.
    None when the video has no ``camera.gravity_world`` (world up) or no ``world_from_camera``."""
    up = (video.meta.get('camera') or {}).get('gravity_world')
    pose = video.arrays.get('world_from_camera')
    if up is None or pose is None:
        return None
    up = np.asarray(up, np.float64)
    R = np.asarray(pose, np.float64)[list(rows), :3, :3]
    down = -np.einsum('tji,j->ti', R, up / np.linalg.norm(up))
    down /= np.linalg.norm(down, axis=-1, keepdims=True)
    return np.where(np.isfinite(down).all(-1, keepdims=True), down, np.nan)
