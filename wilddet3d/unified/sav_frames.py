"""SA-V video frames as WildDet3D image samples (unified S1), pre-WT3D reader.

Kept to resume or reproduce runs started before the WT3D-Video format (s1_v2); new runs read
WT3D splits with ``wilddet3d.unified.wt3d_frames.WT3DFramesAsImages``.

One random 6 FPS frame per video (NativeMaskVideoDataset with clip_length=1,
require_3d, optional flip) is converted to the WildDet3D post-transform sample
format, so it joins the WildDet3D mixture unchanged:

- RGB: identical 1008 centre-pad geometry; SAM normalization -> ImageNet
  normalization. V2 pads with the ImageNet mean in SAM coordinates, which maps
  to exactly 0 here, i.e. WildDet3D's zero padding.
- Objects: visible objects with a measured 3D box; 2D box from the manual mask
  (padded input pixels), camera-frame 3D box [cx,cy,cz,W,L,H,qw,qx,qy,qz] (same
  layout as COCO3DDataset), manual mask, VLM category label as text.
- Depth: the 72x72 VGGT patch cache expanded to 14x14 constant cells (missing = 0),
  so the model's GPU valid-mean pooling returns exactly the cached patch values.
"""
from __future__ import annotations

import gzip
import json
import tarfile
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], np.float32)


def sam_to_imagenet(images):
    """[3,H,W] SAM-normalized tensor -> [1,H,W,3] ImageNet-normalized float32."""
    x01 = (images.float().permute(1, 2, 0).numpy() + 1) / 2
    return ((x01 - IMAGENET_MEAN) / IMAGENET_STD)[None].astype(np.float32)


def expand_patch_depth(depth_patch, patch=14):
    """[72,72] metres (-1 missing) -> [1008,1008] constant cells (0 missing)."""
    d = np.asarray(depth_patch, np.float32)
    d = np.where(d > 0, d, 0).astype(np.float32)
    return np.repeat(np.repeat(d, patch, 0), patch, 1)


class SavFramesAsImages(Dataset):
    def __init__(self, manifest, rgb_root, cache_root, native_depth_root, *, hflip_probability=0.5,
                 max_objects=16, seed=0):
        from wilddet3d.data.legacy.native_mask_sav import NativeMaskVideoDataset
        self.video = NativeMaskVideoDataset(
            manifest, rgb_root, cache_root, native_depth_root=native_depth_root, clip_length=1, sampling_fps=6,
            random_start=True, depth_dropout=False, photometric=False, require_3d=True, max_objects=max_objects,
            hflip_probability=hflip_probability, skip_invalid=True, seed=seed)
        self.cache_root, self.max_objects = Path(cache_root), int(max_objects)
        self._records = {r['video_id']: r for r in self.video.records}
        self._labels = {}

    def __len__(self):
        return len(self.video)

    def prompt_stats(self, index):
        """(categories, vocabulary) estimate for the rank-balanced sampler: one label per object
        with a 3D box in the drawn frame (mean over the video), vocabulary = present labels."""
        from wilddet3d.training.balanced_sampler import manifest_cost
        objects = manifest_cost(self.video.records[index], self.max_objects)
        return objects, objects

    def labels(self, record):
        vid = record['video_id']
        if vid not in self._labels:
            names = {}
            with tarfile.open(self.cache_root / record['container']) as tar:
                with gzip.GzipFile(fileobj=tar.extractfile('predictions.jsonl.gz')) as stream:
                    for line in stream:
                        row = json.loads(line)
                        names.setdefault(int(row['masklet_id']), str(row.get('label') or 'object'))
            self._labels[vid] = names
        return self._labels[vid]

    def __getitem__(self, index):
        # Plain integer indices would always map to the same (epoch 0) frame of a video; draw the
        # frame-selection epoch per call from the worker RNG so every visit samples a new frame.
        sample = self.video[(int(index), int(np.random.randint(0, 2**31 - 1)), 0)]
        inputs, targets, meta = sample['inputs'], sample['targets'], sample['meta']
        record = self._records[meta['video_id']]
        names = self.labels(record)
        keep = (targets['visible'][0] & targets['visibility_known'][0] & targets['box2d_valid'][0]
                & targets['has_measurement'][0] & targets['valid3d_components'][0].all(-1)).numpy()
        ids = [int(i) for i in inputs['object_ids']]
        kept = [j for j in range(len(ids)) if keep[j]]
        labels = [names.get(ids[j], 'object') for j in kept]
        vocab = sorted(set(labels))
        classes = np.array([vocab.index(x) for x in labels], np.int64)
        spec = inputs['preprocessing']
        h, w = spec['source_hw']
        K = inputs['intrinsics'][0].numpy().astype(np.float32)
        out = dict(
            sample_names=f"{meta['video_id']}_{int(inputs['source_frame_indices'][0])}",
            dataset_name='SAV_frames', boxes2d_names=vocab, text_prompt_mapping=None,
            images=sam_to_imagenet(inputs['images'][0]), input_hw=(1008, 1008),
            original_hw=(h, w), intrinsics=K, original_intrinsics=K,
            boxes2d=targets['boxes2d_xyxy_px'][0][kept].numpy().astype(np.float32),
            boxes2d_classes=classes,
            boxes3d=targets['boxes3d_cam'][0][kept].numpy().astype(np.float32),
            boxes3d_classes=classes.copy(),
            ignore_boxes2d=np.zeros((0, 4), np.float32), ignore_class_ids=np.zeros((0,), np.int64),
            masks2d=targets['masks'][0][kept].numpy().astype(np.uint8),
            depth_maps=expand_patch_depth(inputs['depth_patches'][0, 0].numpy()),
            padding=[int(x) for x in spec['padding']])
        return out
