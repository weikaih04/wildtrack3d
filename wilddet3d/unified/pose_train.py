"""Category-level 9D pose fine-tuning of the unified model (UNIFIED_POSE_SPLITS, configs/training/unified_s1.py).

Single RGB-D frames of WT3D-format Omni6DPose (SOPE) scenes, every object prompted with its GT mask, the tracker
branch's 3D readout supervised with the object's canonical pose:

- ``PoseFramesAsImages``: WT3D frames as WildDet3D image samples with ``rotation_policy='per_frame'`` (no W<=L /
  yaw fold) and no horizontal flip (a mirrored pose is a different, mirror-image object), plus per object the
  rotations that leave the object unchanged (``sym_rotations``) and whether its rotation is supervised.
- ``symmetry_rotations``: Omni6DPose symmetry labels -> right multipliers of R_cam in the WildDet3D local frame.
  The converter stores R_cam = R_obj P with P = diag(1, -1, -1) (scripts/data_prep/wt3d/convert_omni6dpose.py), so
  an object-frame symmetry S gives R_cam S' with S' = P^T S P; for rotations about x, y, z that is the same axis
  with the angle negated, and every angle set below is closed under negation, so the set is unchanged.
  Like F2G-Pose, the angle sets per axis are none {0}, half {0, 180}, quarter {0, 90, 180, 270}, any (continuous;
  ``any_steps`` samples), combined as Rz Ry Rx; objects with two or more continuous axes (spheres) get no
  rotation loss.
- ``Video3DLoss`` (clip_start) reads ``sym_rotations`` from the targets and takes the rotation loss as the
  minimum over this set instead of the four W/L-swapping box-equivalent rotations; ``UnifiedCollator`` forces mask
  prompts for samples that carry it.
- ``build_unified_pose``: ``build_unified_s1`` with the 3D losses reaching the trained ViT blocks (as in S2).
"""
from __future__ import annotations

import numpy as np

from .wt3d_frames import WT3DFramesAsImages

ANGLES = {'none': (0.,), 'half': (0., 180.), 'quarter': (0., 90., 180., 270.)}


def _axis_rotation(axis, degrees):
    a = np.deg2rad(degrees)
    c, s = np.cos(a), np.sin(a)
    if axis == 'x':
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    if axis == 'y':
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def symmetry_rotations(symmetry, any_steps=360):
    """Omni6DPose symmetry dict {'x','y','z': none|half|quarter|any} -> ([K,3,3] float32 local-frame
    multipliers, rotation supervised?). Unknown labels raise."""
    sets = {}
    for axis in 'xyz':
        label = (symmetry or {}).get(axis, 'none')
        if label == 'any':
            sets[axis] = tuple(np.arange(any_steps) * 360. / any_steps)
        elif label in ANGLES:
            sets[axis] = ANGLES[label]
        else:
            raise ValueError(f'unknown symmetry label {label!r}')
    continuous = sum((symmetry or {}).get(axis) == 'any' for axis in 'xyz')
    if continuous >= 2:
        return np.eye(3, dtype=np.float32)[None], False
    mats = [_axis_rotation('z', c) @ _axis_rotation('y', b) @ _axis_rotation('x', a)
            for c in sets['z'] for b in sets['y'] for a in sets['x']]
    return np.stack(mats).astype(np.float32), True


class PoseFramesAsImages(WT3DFramesAsImages):
    def __init__(self, splits, root, *, any_steps=360, **kwargs):
        kwargs.update(hflip_probability=0.0, rotation_policy='per_frame', emit_track_ids=True)
        super().__init__(splits, root, **kwargs)
        self.any_steps = int(any_steps)
        self._symmetry = {}

    def _track_symmetry(self, video_index):
        if video_index not in self._symmetry:
            tracks = self.video._video(video_index).meta['tracks']
            self._symmetry[video_index] = {int(t['track_id']): symmetry_rotations(t.get('symmetry'), self.any_steps)
                                           for t in tracks}
        return self._symmetry[video_index]

    def __getitem__(self, index):
        out = super().__getitem__(index)
        table = self._track_symmetry(out.pop('video_index'))
        groups = [table[int(i)] for i in out.pop('track_ids')]
        k = max([len(g[0]) for g in groups], default=1)
        # Pad each object's set to K with its first element (the identity): the minimum is unchanged.
        out['sym_rotations'] = np.stack([np.concatenate([g[0], np.repeat(g[0][:1], k - len(g[0]), 0)])
                                         for g in groups]) if groups else np.zeros((0, 1, 3, 3), np.float32)
        out['rotation_supervised'] = np.array([g[1] for g in groups], bool)
        return out


def build_unified_pose(*, lift_trunk_grad=True, **kwargs):
    """``build_unified_s1`` whose lift keeps the image features' graph (3D losses reach the trained ViT blocks)."""
    from .build import build_unified_s1
    model = build_unified_s1(**kwargs)
    if getattr(model.lift, 'kind', 'boxer') == 'boxer':
        model.lift.boxer.trunk_grad = bool(lift_trunk_grad)
    elif getattr(model.lift, 'readout3d', None) is not None:
        model.lift.readout3d.boxer.trunk_grad = bool(lift_trunk_grad)
    return model
