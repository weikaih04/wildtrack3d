"""Model inputs from WT3D-Video files: the one assembly used by training and evaluation.

WT3D files are in original pixels. The model sees the WildDet center-pad geometry (aspect-preserving
resize + centered padding to 1008, SAM normalisation), intrinsics transformed to that image, a
per-frame ``camera_valid`` flag and the V2 72x72 depth cache. ``WT3DClipDataset`` (training) and
``WildTrack3DRunner`` (evaluation) both build their inputs here, so a frame and an object box enter the
model the same way in both:

* ``FrameGeometry(source_hw)``: the center-pad spec plus the reader interface the existing image/mask
  helpers expect (``prepare_clip_images``, ``_mask_box``, ``original_mask``).
* ``frame_inputs(video, rows, root, ...)``: images, intrinsics, camera_valid, depth, coverage,
  frame indices, timestamps and the preprocessing spec of the given frame rows.
* ``object_box(video, geometry, row, column)``: the object's 2D box in the padded image -- from the
  stored mask after the fixed resize when there is one (exactly the SA-V training box), else
  ``bbox2D_tight`` (or ``bbox2D_trunc``) mapped into the padded image -- with its visibility state.
  It is the training target box, the training initial box and the evaluation prompt box.
* ``to_padded`` / ``from_padded``: continuous box mapping between original and padded pixels.
"""
from __future__ import annotations

import numpy as np

from .schema import resolve, sha256_file

IMAGE_SIZE = 1008


class FrameGeometry:
    """Center-pad geometry of one original frame size, with the reader interface of the V2 helpers."""

    def __init__(self, source_hw):
        from wilddet3d.data.native_preprocessing import centerpad_preprocessing
        source_hw = [int(source_hw[0]), int(source_hw[1])]
        self.spec = centerpad_preprocessing(source_hw)
        self.rgb_spec = dict(source_hw=source_hw, saved_hw=source_hw, crop_xyxy=[0, 0, source_hw[1], source_hw[0]],
                             source_to_saved_affine=np.eye(3).tolist())
        self.contract = dict(preprocessing=self.spec)

    def align_rgb(self, image):
        if list(image.size[::-1]) != self.rgb_spec['source_hw']:
            raise ValueError('V2 RGB must use the original displayed source frame')
        return image


def to_padded(boxes, spec):
    """Original-pixel xyxy -> center-padded 1008 pixels."""
    sx, sy = spec['scale_xy']
    left, _, top, _ = spec['padding']
    boxes = np.asarray(boxes, np.float64)
    return np.stack([boxes[..., 0]*sx + left, boxes[..., 1]*sy + top, boxes[..., 2]*sx + left, boxes[..., 3]*sy + top], -1)


def from_padded(boxes, spec):
    """Center-padded 1008 pixels -> original-pixel xyxy (clipped to the image)."""
    sx, sy = spec['scale_xy']
    left, _, top, _ = spec['padding']
    h, w = spec['source_hw']
    boxes = np.asarray(boxes, np.float64)
    out = np.stack([(boxes[..., 0]-left)/sx, (boxes[..., 1]-top)/sy, (boxes[..., 2]-left)/sx, (boxes[..., 3]-top)/sy], -1)
    out[..., [0, 2]] = out[..., [0, 2]].clip(0, w)
    out[..., [1, 3]] = out[..., [1, 3]].clip(0, h)
    return out


def _box_to_padded(box, spec):
    """One original-pixel box -> padded pixels clipped to the resized image, and whether it has area."""
    rh, rw = spec['resized_hw']
    left, _, top, _ = spec['padding']
    x1, y1, x2, y2 = to_padded(box, spec) - np.array([left, top, left, top])
    out = np.array([np.clip(x1, 0, rw)+left, np.clip(y1, 0, rh)+top, np.clip(x2, 0, rw)+left, np.clip(y2, 0, rh)+top],
                   np.float32)
    return out, bool(out[2] > out[0] and out[3] > out[1])


def object_rle(video, row, column):
    """COCO RLE (original size) of the stored mask of (frame row, track column), or None."""
    a = video.arrays
    if 'mask_index' not in a:
        return None
    index = a['mask_index']
    hit = np.flatnonzero((index[:, 0] == row) & (index[:, 1] == column))
    if not len(hit):
        return None
    _, _, offset, length = index[hit[0]]
    height, width = video.image_hw
    return {'size': [height, width], 'counts': a['mask_rle'][offset:offset+length].tobytes()}


def object_box(video, geometry, row, column):
    """(padded box float32[4], visibility known, visible, RLE or None) of one object at one frame row.

    ``presence = -1`` -> unknown; ``0`` -> known absent; ``1`` -> the stored mask after the fixed
    resize (SA-V training box), else ``bbox2D_tight`` / ``bbox2D_trunc`` mapped to the padded image;
    a box that vanishes after the resize counts as known and not visible.
    """
    from wilddet3d.data.clip_ops import _mask_box
    from .boxes import box_present
    a = video.arrays
    presence = int(a['presence'][row, column])
    if presence == -1:
        return np.zeros(4, np.float32), False, False, None
    if presence == 0:
        return np.zeros(4, np.float32), True, False, None
    rle = object_rle(video, row, column)
    if rle is not None:
        box, known, visible = _mask_box(rle, geometry)
        return np.asarray(box, np.float32), known, visible, rle
    tight = a['bbox2D_tight'][row, column]
    source = tight if box_present(tight) else a['bbox2D_trunc'][row, column]
    if not box_present(source):
        return np.zeros(4, np.float32), True, False, None
    box, visible = _box_to_padded(source, geometry.spec)
    return (box if visible else np.zeros(4, np.float32)), True, visible, None


def has_masks(video):
    """True when the video stores instance masks (then masks are complete for every present object)."""
    return 'mask_index' in video.arrays


def frame_inputs(video, rows, root=None, *, use_depth=True, verify_depth=True, verified=None,
                 photometric=False, seed=0, full_depth_root=None):
    """Model inputs of frame ``rows`` (in order) of one WT3D video.

    Returns dict(images [T,3,1008,1008] float32 SAM-normalised and padded, intrinsics [T,3,3] (identity
    where camera_valid is False), camera_valid [T] bool, depth_patches / depth_coverage [T,1,72,72]
    (-1 / 0 without depth), source_frame_indices [T] int64, timestamps_s [T] float64, preprocessing,
    geometry). ``verified``: a set remembering depth caches whose sha256 was already checked.
    ``full_depth_root``: also return ``depth_full`` [T,1,1008,1008] FP32 metres in the same centre-pad
    geometry (0 = invalid / padding / no stored map) and ``depth_full_available`` [T] bool, read from
    ``<full_depth_root>/<dataset>/<split>/<video_id>`` (``wilddet3d.wt3d.full_depth``); all 0 when
    ``use_depth`` is False or the video has no stored map.
    """
    import torch
    from PIL import Image
    from wilddet3d.data.native_depth_cache import read_native_depth
    from wilddet3d.data.patch_depth_cache import transform_intrinsics
    from wilddet3d.data.clip_ops import prepare_clip_images
    from .frames import load_frames

    rows = [int(r) for r in rows]
    a = video.arrays
    geometry = FrameGeometry(video.image_hw)
    spec = geometry.spec
    t = len(rows)
    images = prepare_clip_images([Image.fromarray(x) for x in load_frames(video, rows, root=root)], geometry,
                                 photometric=photometric, seed=seed)
    camera_valid = torch.from_numpy(a['camera_valid'][rows].copy() if 'camera_valid' in a else np.ones(t, bool))
    intrinsics = torch.eye(3, dtype=torch.float32).repeat(t, 1, 1)
    for step, r in enumerate(rows):
        if camera_valid[step]:
            intrinsics[step] = torch.from_numpy(transform_intrinsics(video.K(r if a['K'].ndim == 3 else None), spec))
    frames = [int(a['frame_index'][r]) for r in rows]
    depth = torch.full((t, 1, 72, 72), -1., dtype=torch.float32)
    coverage = torch.zeros_like(depth)
    info = video.meta['modalities'].get('depth') if use_depth else None
    if info:
        path = resolve(info['path'], root)
        key = (str(path), info.get('sha256'))
        if verify_depth and (verified is None or key not in verified):
            if not info.get('sha256') or sha256_file(path) != info['sha256']:
                raise ValueError(f'{video.video_id}: depth cache requires its recorded sha256')
            if verified is not None:
                verified.add(key)
        depth, coverage = read_native_depth(path, video_id=video.video_id, preprocessing=spec, frames=frames)
    out = dict(images=images, intrinsics=intrinsics, camera_valid=camera_valid, depth_patches=depth,
               depth_coverage=coverage, source_frame_indices=torch.tensor(frames, dtype=torch.int64),
               timestamps_s=torch.from_numpy(a['timestamp_s'][rows].astype(np.float64)), preprocessing=spec,
               geometry=geometry)
    if full_depth_root is not None:
        from .full_depth import read_full_depth, video_dir
        directory = video_dir(full_depth_root, video.meta['dataset'], video.meta['split'], video.video_id)
        if use_depth:
            full, available = read_full_depth(directory, video_id=video.video_id, preprocessing=spec, frames=frames)
        else:
            full, available = torch.zeros(t, 1, 1008, 1008), [False]*t
        out.update(depth_full=full, depth_full_available=torch.tensor(available, dtype=torch.bool))
    return out
