"""WT3D-Video v1 frames as WildDet3D image samples (unified S1).

One random frame per video (``WT3DClipDataset`` with clip_length=1, sampling_fps 6, require_3d,
optional flip) is converted to the WildDet3D post-transform sample format, so it joins the
WildDet3D mixture unchanged. Same conversion as the pre-WT3D ``SavFramesAsImages``; on SA-V the
two readers give the same samples (tests/test_unified_wt3d_frames.py).

- RGB: identical 1008 centre-pad geometry; SAM normalization -> ImageNet normalization.
- Objects: visible objects with a measured 3D box; 2D box from the mask or the stored 2D box
  (padded input pixels), camera-frame 3D box [cx,cy,cz,W,L,H,qw,qx,qy,qz] (COCO3DDataset layout),
  masks where the dataset stores them, category text as the prompt. SA-V v1 files carry no
  category (``category_name`` null), so SA-V reads the VLM label from the label package the
  file was converted from (``source.label_package``, by masklet id).
- Depth: the 72x72 patch cache expanded to 14x14 constant cells (missing = 0), so the model's
  GPU valid-mean pooling returns exactly the cached patch values; with ``full_depth_root`` the
  frame's full-resolution map instead (``WT3DClipDataset(full_depth_root=...)``, 0 = invalid).
"""
from __future__ import annotations

import gzip
import json
import os
import tarfile

import numpy as np
from torch.utils.data import Dataset

from .sav_frames import expand_patch_depth, sam_to_imagenet


def label_package_names(path):
    """{masklet id: VLM label} from a WildTrack3D SA-V label package."""
    names = {}
    with tarfile.open(path) as tar:
        with gzip.GzipFile(fileobj=tar.extractfile('predictions.jsonl.gz')) as stream:
            for line in stream:
                row = json.loads(line)
                names.setdefault(int(row['masklet_id']), str(row.get('label') or 'object'))
    return names


class WT3DFramesAsImages(Dataset):
    def __init__(self, splits, root, registry=None, *, sampling_fps=6, hflip_probability=0.5, max_objects=16,
                 seed=0, verify_files=True, full_depth_root=None, rotation_policy='clip_start', emit_track_ids=False):
        from wilddet3d.data.wt3d_clip import WT3DClipDataset
        self.video = WT3DClipDataset(
            splits, root, clip_length=1, sampling_fps=sampling_fps, random_start=True, depth_dropout=False,
            photometric=False, require_3d=True, max_objects=max_objects, hflip_probability=hflip_probability,
            skip_invalid=True, seed=seed, registry=registry, verify_files=verify_files,
            full_depth_root=full_depth_root, rotation_policy=rotation_policy)
        # emit_track_ids: also return the kept objects' track ids and the video index (pose subclasses
        # look up per-track metadata such as symmetry); off by default, the WildDet3D sample is unchanged.
        self.emit_track_ids = bool(emit_track_ids)
        self.max_objects = int(max_objects)
        self._index = {(r['dataset'], r['video_id']): i for i, r in enumerate(self.video.records)}
        self._names = {}

    def __len__(self):
        return len(self.video)

    def prompt_stats(self, index):
        """(categories, vocabulary) estimate for the rank-balanced sampler (tracks per video, capped)."""
        from wilddet3d.training.balanced_sampler import manifest_cost
        objects = manifest_cost(self.video.records[index], self.max_objects)
        return objects, objects

    def names(self, index):
        """{track id: category text} of one video."""
        if index not in self._names:
            video = self.video._video(index)
            tracks = video.meta['tracks']
            names = {int(t['track_id']): t['category_name'] for t in tracks if t.get('category_name')}
            package = video.meta['source'].get('label_package')
            # The SA-V label packages may be absent. Every SA-V track with a 3D box
            # already carries its VLM label as category_name (convert_sav --backfill-categories) and only such tracks are kept below, so a missing package leaves the kept labels unchanged.
            if len(names) < len(tracks) and package and os.path.exists(package):
                labels = label_package_names(package)
                for t in tracks:
                    masklet = (t.get('source_ids') or {}).get('masklet_id')
                    if int(t['track_id']) not in names and masklet is not None:
                        names[int(t['track_id'])] = labels.get(int(masklet), 'object')
            self._names[index] = names
        return self._names[index]

    def __getitem__(self, index):
        # Plain integer indices would always map to the same (epoch 0) frame of a video; draw the
        # frame-selection epoch per call from the worker RNG so every visit samples a new frame.
        sample = self.video[(int(index), int(np.random.randint(0, 2**31 - 1)), 0)]
        inputs, targets, meta = sample['inputs'], sample['targets'], sample['meta']
        names = self.names(self._index[meta['dataset'], meta['video_id']])   # skip_invalid may replace the video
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
            dataset_name=f"WT3D_{meta['dataset']}_frames", boxes2d_names=vocab, text_prompt_mapping=None,
            images=sam_to_imagenet(inputs['images'][0]), input_hw=(1008, 1008),
            original_hw=(h, w), intrinsics=K, original_intrinsics=K,
            boxes2d=targets['boxes2d_xyxy_px'][0][kept].numpy().astype(np.float32),
            boxes2d_classes=classes,
            boxes3d=targets['boxes3d_cam'][0][kept].numpy().astype(np.float32),
            boxes3d_classes=classes.copy(),
            ignore_boxes2d=np.zeros((0, 4), np.float32), ignore_class_ids=np.zeros((0,), np.int64),
            depth_maps=(inputs['depth_full'][0, 0].numpy() if 'depth_full' in inputs
                        else expand_patch_depth(inputs['depth_patches'][0, 0].numpy())),
            padding=[int(x) for x in spec['padding']])
        if bool(targets['mask_valid'][0][kept].all()):     # every kept object has a stored mask
            out['masks2d'] = targets['masks'][0][kept].numpy().astype(np.uint8)
        if self.emit_track_ids:
            out['track_ids'] = np.array([ids[j] for j in kept], np.int64)
            out['video_index'] = self._index[meta['dataset'], meta['video_id']]
        return out
