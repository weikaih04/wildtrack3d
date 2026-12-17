"""Per-video gravity for WT3D videos without a gravity-aligned world (SA-V, HOI4D), from G3T.

G3T (Nagoor Kani & Snavely 2026, arXiv 2605.27372, code github.com/g3t-paper/g3t, weights HF
``thatbrguy/g3t``) is VGGT fine-tuned on gravity-aligned data; its local camera head predicts every
input frame's rotation to an upright gravity frame (+y = down), reasoning over all frames jointly.
The per-frame directions are rotated into the video's world frame (``world_from_camera``) and
averaged robustly, giving one world gravity per video; ``down_in_camera`` maps it back to every frame.

Replaced GeoCalib (single image) on 2026-10-24: on close-ups of a table top GeoCalib was 57-89 deg off
(HOI4D ...S285-s01-T6: 6 of 12 frames, the robust mean picked that cluster); G3T on the same frames
was within 0.4-1.7 deg of the depth table plane, its frames agree to 0.5 deg (median) in the world.

Conventions: OpenCV camera (x right, y down, z forward); ``down`` = unit gravity direction (pointing
to the ground). G3T's gravity frame is OpenCV-like (+y down): down in camera = R_gravity->camera[:, 1].
The code is not a pip package: ``WT3D_G3T_CODE`` = a checkout of the G3T repo (its ``vggt`` package),
``WT3D_G3T_WEIGHTS`` = local weights directory or HF id (default ``thatbrguy/g3t``).
"""
from __future__ import annotations

import os
import sys

import numpy as np

METHOD = 'g3t_v1'           # gravity record / meta camera.gravity_source.method
OUTLIER_DEG = 10.0
G3T_INPUT = 518             # G3T inference resolution (square, black padding, as run_inference.py)


def frame_rows(video, count):
    """Evenly spaced frame rows with a known camera (at most ``count``)."""
    ok = np.flatnonzero(np.asarray(video.arrays.get('camera_valid', np.ones(video.num_frames, bool))))
    if not len(ok):
        return []
    return sorted({int(r) for r in ok[np.linspace(0, len(ok) - 1, min(count, len(ok))).round().astype(int)]})


def prep_frame(image):
    """RGB uint8 [H,W,3] -> uint8 [1024,1024,3]: centre-pad to a black square, bicubic (G3T run_inference.py)."""
    from PIL import Image
    h, w = image.shape[:2]
    m = max(h, w)
    sq = Image.new('RGB', (m, m))
    sq.paste(Image.fromarray(np.ascontiguousarray(image)), ((m - w) // 2, (m - h) // 2))
    return np.asarray(sq.resize((1024, 1024), Image.Resampling.BICUBIC))


class GravityEstimator:
    """G3T on one video's frames at once -> per-frame down in each camera."""

    def __init__(self, device='cuda', weights=None, code=None):
        import torch
        code = code or os.environ.get('WT3D_G3T_CODE')
        if code and code not in sys.path:
            sys.path.insert(0, code)
        from vggt.models.g3t import G3T
        from vggt.utils.pose_enc import pose_encoding_to_extri_intri
        self.torch, self.device, self._decode = torch, device, pose_encoding_to_extri_intri
        self.model = G3T.from_pretrained(weights or os.environ.get('WT3D_G3T_WEIGHTS', 'thatbrguy/g3t'))
        self.model = self.model.to(device).eval()

    def frames(self, images, prepared=False):
        """RGB uint8 images of one video (``prepared``: already ``prep_frame``d) -> down [N,3] in each camera."""
        torch = self.torch
        x = np.stack([im if prepared else prep_frame(im) for im in images])
        x = torch.from_numpy(x).to(self.device).permute(0, 3, 1, 2).float() / 255
        x = torch.nn.functional.interpolate(x, size=(G3T_INPUT, G3T_INPUT), mode='bilinear', align_corners=False)
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16, enabled=self.device != 'cpu'):
            pred = self.model(images=x[None])
        g2c, _ = self._decode(pred['local_pose_enc'].float(), x.shape[-2:], pose_encoding_type='noT_quaR_FoV')
        down = g2c[0, :, :3, 1].double().cpu().numpy()     # gravity frame +y (down) in camera coordinates
        return down / np.linalg.norm(down, axis=1, keepdims=True)


def robust_mean(dirs):
    """Unit vectors [N,3] -> (mean unit vector, mask of inliers): drop > max(OUTLIER_DEG, median angle)."""
    keep = np.ones(len(dirs), bool)
    for _ in range(5):
        m = dirs[keep].sum(0)
        m /= np.linalg.norm(m)
        ang = np.degrees(np.arccos(np.clip(dirs @ m, -1, 1)))
        new = ang <= max(OUTLIER_DEG, np.percentile(ang, 50))
        if new.sum() < 2 or (new == keep).all():
            break
        keep = new
    return m, keep


def video_frames(video, *, count=24, root=None):
    """CPU half of ``video_gravity`` -> (rows, prepared frames uint8 [N,1024,1024,3]) or None without poses."""
    from .frames import load_frames
    rows = frame_rows(video, count)
    if video.arrays.get('world_from_camera') is None or not rows:
        return None
    return rows, np.stack([prep_frame(im) for im in load_frames(video, rows, root=root)])


def world_gravity(world_from_camera, rows, down_c):
    """Per-frame camera downs [N,3] of ``rows`` -> the gravity record (see ``video_gravity``)."""
    Rwc = np.asarray(world_from_camera, np.float64)[rows, :3, :3]
    down_w = np.einsum('nij,nj->ni', Rwc, down_c)
    mean, keep = robust_mean(down_w)
    spread = np.degrees(np.arccos(np.clip(down_w @ mean, -1, 1)))
    return dict(method=METHOD, down_world=mean.tolist(), frames=[int(r) for r in rows], inliers=int(keep.sum()),
                spread_deg=float(np.median(spread)), spread_max_deg=float(spread.max()),
                per_frame_down_cam=np.asarray(down_c).tolist())


def video_gravity(video, estimator, *, count=24, root=None):
    """-> dict(method, down_world [3], frames, inliers, spread_deg, spread_max_deg, per_frame_down_cam)
    or None without poses. ``spread_*`` = angles of the per-frame world estimates to the mean (all frames)."""
    got = video_frames(video, count=count, root=root)
    if got is None:
        return None
    rows, frames = got
    return world_gravity(video.arrays['world_from_camera'], rows, estimator.frames(frames, prepared=True))


def check_record(record):
    """Raise for a gravity record not made by the current estimator (GeoCalib records are refused)."""
    if record.get('method') != METHOD:
        raise ValueError(f"{record.get('video_id')}: gravity record method {record.get('method')!r} != {METHOD!r} "
                         "(GeoCalib records before 2026-10-24 are wrong on close-ups): re-run estimate_gravity.py")


def down_in_camera(world_from_camera, down_world):
    """[F,4,4] poses + world down [3] -> down [F,3] in every camera frame."""
    R = np.asarray(world_from_camera, np.float64)[:, :3, :3]
    return np.einsum('fji,j->fi', R, np.asarray(down_world, np.float64))


def relabel_to_gravity(R_world_object, down_world):
    """Object->world rotations [..., 3, 3] + world down [3] -> (Q [..., 3, 3], order [..., 3]).

    WT3D/WildDet3D box axes from object axes: local y = the object axis closest to gravity, pointing
    down; local x = the first remaining object axis; local z = x cross y (det Q = +1). Box-local
    extents (L, H, W) = object extents[order]. Same rule as the CA-1M / ADT converters.
    """
    R = np.asarray(R_world_object, np.float64)
    down = np.einsum('...ji,j->...i', R, np.asarray(down_world, np.float64))   # down in object axes
    k = np.argmax(np.abs(down), -1)
    rest = np.array([[1, 2], [0, 2], [0, 1]])[k]
    i, j = rest[..., 0], rest[..., 1]
    Q = np.zeros(R.shape)
    sign = np.sign(np.take_along_axis(down, k[..., None], -1)[..., 0])          # |down_k| >= 1/sqrt(3)
    np.put_along_axis(Q[..., 0], i[..., None], 1.0, -1)
    np.put_along_axis(Q[..., 1], k[..., None], sign[..., None], -1)
    Q[..., 2] = np.cross(Q[..., 0], Q[..., 1])
    return Q, np.stack([i, k, j], -1)


AXIS_NAMING = 'track_fixed_v1'    # meta provenance.axis_naming of files whose tracks are named once (2026-10-23)
PER_FRAME_DATASETS = ('hoi4d', 'adt', 'sav')   # converted per frame 2026-10-11..10-23: refused without the tag


def check_axis_naming(meta):
    """Raise for a file of a dataset that was relabelled per frame (10-11..10-23) and not reconverted."""
    if meta.get('dataset') in PER_FRAME_DATASETS and (meta.get('provenance') or {}).get('axis_naming') != AXIS_NAMING:
        raise ValueError(f"{meta.get('dataset')}/{meta.get('video_id')}: box axes were relabelled per frame "
                         f"(no provenance.axis_naming={AXIS_NAMING!r}); reconvert this split")


def track_relabel(R_world_object, down_world, valid=None):
    """One fixed relabelling for a whole track (the WT3D storage rule, 2026-10-23).

    ``R_world_object`` [F, 3, 3] (any frame in which ``down_world`` is expressed), ``valid`` [F] bool.
    The axes are named once, at the first valid frame, with ``relabel_to_gravity``; every frame uses the
    same Q, so the stored labels follow the object (a cup poured over keeps its height axis on the cup).
    -> (Q [3, 3], order [3], anchor frame index or -1 when no frame is valid: Q = identity).
    Never relabel per frame: an object tipped past 45 deg would switch its height axis (a 90 deg label
    jump with swapped extents). Gravity canonicalisation for training happens at the clip's first frame
    in the loader (``rotation_continuity.gravity_anchor``).
    """
    R = np.asarray(R_world_object, np.float64)
    ok = np.ones(len(R), bool) if valid is None else np.asarray(valid, bool)
    if not ok.any():
        return np.eye(3), np.arange(3), -1
    t = int(np.flatnonzero(ok)[0])
    Q, order = relabel_to_gravity(R[t], down_world)
    return Q, order, t
