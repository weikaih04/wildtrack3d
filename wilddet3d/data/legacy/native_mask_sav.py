"""V2 clips: WildDet center-padded original RGB/masks and transformed cameras.

The old cache is used for metric 3D labels and saved-frame cameras only. Its
letterboxed/cropped depth is deliberately not relabeled as original-frame depth.
"""
from copy import deepcopy
import hashlib
from pathlib import Path

import numpy as np
import torch

from ..patch_depth_cache import transform_intrinsics
from ..clip_contract import NATIVE_MASK_SCHEMA, original_mask, validate_native_mask_sample
from ..clip_ops import _sha256
from .sav_video import SavVideoDataset
from ..native_preprocessing import centerpad_preprocessing


class _OriginalFrameReader:
    def __init__(self, reader):
        self.base = reader
        source_hw = reader.contract['source_hw']
        self.rgb_spec = dict(source_hw=source_hw, saved_hw=source_hw,
                             crop_xyxy=[0, 0, source_hw[1], source_hw[0]],
                             source_to_saved_affine=np.eye(3).tolist())
        self.contract = deepcopy(reader.contract)
        self.contract['preprocessing'] = centerpad_preprocessing(source_hw)
        self.source_from_saved = np.linalg.inv(np.asarray(reader.rgb_spec['source_to_saved_affine'], dtype=np.float32))

    def align_rgb(self, image):
        if list(image.size[::-1]) != self.rgb_spec['source_hw']:
            raise ValueError('V2 RGB must use the original displayed source frame')
        return image

    def observation(self, frame):
        slot = self.base.slots.get(frame)
        if slot is None:
            return None
        k = self.source_from_saved @ self.base.arrays['intrinsics_saved'][slot]
        return dict(depth_patch=np.full((72, 72), -1., np.float32),
                    depth_coverage=np.zeros((72, 72), np.float32),
                    intrinsics=transform_intrinsics(k, self.contract['preprocessing']))


class NativeMaskVideoDataset(SavVideoDataset):
    """Reuse exact-frame sampling and 3D joins; opt into a separate V2 schema."""
    def __init__(self, *args, native_depth_root=None, rotation_policy='clip_start',
                 cache_samples=False, skip_invalid=False, hflip_probability=0.0, **kwargs):
        self.native_depth_root = Path(native_depth_root) if native_depth_root is not None else None
        # V2 default: fold the clip's first frame once (rotation_continuity); legacy keeps per_frame.
        self.rotation_policy = rotation_policy
        super().__init__(*args, **kwargs)
        # Fixed diagnostic clips only: identical samples every epoch, so decode/align once.
        self.cache_samples = bool(cache_samples)
        if self.cache_samples and (self.random_start or self.photometric or self.depth_dropout):
            raise ValueError('cache_samples requires fixed clips without photometric/depth augmentation')
        self._sample_cache = {}
        # WildDet3D-style horizontal flip of the whole clip and every target (video_flip).
        self.hflip_probability = float(hflip_probability)
        if self.hflip_probability and self.cache_samples:
            raise ValueError('hflip is a random augmentation; it cannot be cached')
        # Long unattended runs: a malformed sample is logged and replaced by a
        # deterministic other index instead of killing every DDP rank.
        self.skip_invalid = bool(skip_invalid)
        self.skipped = []

    def _load(self, index):
        reader, ids, schedule, slots, rows, cameras, paths = super()._load(index)
        original = _OriginalFrameReader(reader)
        cameras = {f: original.source_from_saved @ k for f, k in cameras.items()}
        return original, ids, schedule, slots, rows, cameras, paths

    def validate_sample(self, sample):
        # Superclass assembles the core fields before the V2 mask extension.
        return sample

    def __getitem__(self, item):
        index = item[0] if isinstance(item, tuple) else item
        if self.cache_samples and index in self._sample_cache:
            sample = deepcopy(self._sample_cache[index])
            # Only provenance depends on epoch/occurrence; recompute it exactly as the base class.
            epoch, occurrence = (item[1], item[2]) if isinstance(item, tuple) else (self.epoch, 0)
            entropy = hashlib.sha256(f'{self.seed}:{epoch}:{occurrence}:{sample["meta"]["video_id"]}'.encode()).digest()
            sample['meta'].update(epoch=epoch, occurrence=occurrence)
            sample['meta']['photometric']['seed'] = int.from_bytes(entropy[8:16], 'little')
            return sample
        if self.skip_invalid:
            sample = self._build_or_replace(item)
        else:
            sample = self._build(item)
        if self.cache_samples:
            self._sample_cache[index] = deepcopy(sample)
        return sample

    def _build_or_replace(self, item):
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
                import sys
                print(f'[NativeMaskVideoDataset] skipped sample {record}', file=sys.stderr, flush=True)
        raise RuntimeError('eight consecutive replacement samples failed')

    def _build(self, item):
        sample = super().__getitem__(item)
        index = item[0] if isinstance(item, tuple) else item
        reader, ids, schedule, *_ = self._load(index)
        inputs, targets, meta = sample['inputs'], sample['targets'], sample['meta']
        columns = [ids.index(i) for i in inputs['object_ids']]
        frames = inputs['source_frame_indices'].tolist()
        masks = torch.stack([torch.stack([
            original_mask(None if schedule[f] is None else schedule[f][j], reader.rgb_spec['source_hw'])
            for j in columns]) for f in frames])
        targets.update(masks=masks, mask_valid=targets['visibility_known'].clone(),
                       mask_source=targets['visibility_known'].to(torch.int64))  # 0 unknown, 1 manual
        depth, coverage = inputs['depth_patches'], inputs['depth_coverage']
        depth_path = self.records[index].get('native_depth')
        if depth_path is not None:
            if self.native_depth_root is None:
                raise ValueError('native_depth manifest entry requires native_depth_root')
            path = self.native_depth_root/depth_path
            if not path.resolve().is_relative_to(self.native_depth_root.resolve()):
                raise ValueError('native depth must remain within the configured cache root')
            expected = self.records[index].get('native_depth_sha256')
            if not isinstance(expected, str) or _sha256(path) != expected:
                raise ValueError('native depth requires its frozen manifest SHA256')
            from ..native_depth_cache import read_native_depth
            depth, coverage = read_native_depth(path, video_id=meta['video_id'],
                                               preprocessing=inputs['preprocessing'], frames=frames)
        available = coverage.flatten(1).any(1).tolist()
        dropped = torch.tensor(meta['depth_dropped'], dtype=torch.bool)
        depth[dropped], coverage[dropped] = -1., 0.
        inputs.update(depth_patches=depth, depth_coverage=coverage)
        meta.update(schema_version=NATIVE_MASK_SCHEMA,
                    depth_available=available, native_depth=depth_path,
                    native_depth_sha256=self.records[index].get('native_depth_sha256'),
                    depth_input_policy='optional_original_frame_centerpad_cache',
                    preprocessing_version='original_frame_wilddet_centerpad_v3')
        if self.hflip_probability:
            epoch, occurrence = (item[1], item[2]) if isinstance(item, tuple) else (self.epoch, 0)
            draw = hashlib.sha256(f'{self.seed}:{epoch}:{occurrence}:{meta["video_id"]}:hflip'.encode()).digest()
            if int.from_bytes(draw[:8], 'little') / 2**64 < self.hflip_probability:
                from ..video_flip import hflip_sample
                sample = hflip_sample(sample)
        return validate_native_mask_sample(sample)
