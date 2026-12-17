"""Clip helpers shared by the video readers (``WT3DClipDataset`` and the legacy SA-V readers).

Exact-frame mp4 decoding (sequential, or keyframe seek with an exactness fallback), the fixed resize +
center-pad image path with SAM photometric augmentation, mask -> padded box, depth dropout, and the
SA-V 3D label -> camera target mapping. No model targets are inferred from predictions, absent
annotations, or nearest depth frames.
"""
from dataclasses import dataclass, field
from fractions import Fraction
import hashlib
from pathlib import Path
import random
from types import SimpleNamespace

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F


PHOTOMETRIC_RECIPE = [
    {'transform': 'ColorJitter', 'consistent_transform': True,
     'brightness': .1, 'contrast': .03, 'saturation': .03, 'hue': None},
    {'transform': 'RandomGrayscale', 'consistent_transform': True, 'p': .05},
    {'transform': 'ColorJitter', 'consistent_transform': False,
     'brightness': .1, 'contrast': .05, 'saturation': .05, 'hue': None},
]


@dataclass
class DecodedFrames:
    images: list
    source_frame_indices: np.ndarray
    timestamps_s: np.ndarray
    metadata: dict = field(default_factory=dict)


def decode_video_frames(path, frame_indices, *, source_hw):
    """Decode exact presentation indices with PTS and explicit display rotation.

    No fps-based timestamps are invented. Sequential counting also supports VFR
    without mistaking source indices for a constant-rate timestamp grid. Only
    selected RGB frames are retained. A future seek optimization must establish
    parity against this reference, including nonzero start PTS and B-frames.
    """
    import av

    requested = [int(i) for i in frame_indices]
    if not requested or requested[0] < 0 or any(b <= a for a, b in zip(requested, requested[1:])):
        raise ValueError('decoder requires strictly increasing source indices')
    selected = set(requested)
    images, timestamps = [], []
    first_pts = previous_pts = None
    rotations = []
    with av.open(str(path)) as container:
        if not container.streams.video:
            raise ValueError('RGB file has no video stream')
        stream = container.streams.video[0]
        stream.thread_type = 'SLICE'
        stream.codec_context.thread_count = 1
        for index, frame in enumerate(container.decode(stream)):
            if frame.pts is None or frame.time_base is None:
                raise ValueError('decoded RGB frame has no PTS/time base')
            timestamp = Fraction(frame.pts) * frame.time_base
            if previous_pts is not None and timestamp <= previous_pts:
                raise ValueError('RGB presentation timestamps are not increasing')
            previous_pts = timestamp
            if first_pts is None:
                first_pts = timestamp
            if index in selected:
                rotation = float(frame.rotation)
                quarter = round(rotation/90)
                if abs(rotation-quarter*90) > 1e-4:
                    raise ValueError('unsupported non-right-angle video rotation')
                for side in frame.side_data:
                    if side.type.name == 'DISPLAYMATRIX':
                        matrix = np.frombuffer(bytes(side), dtype=np.int32).reshape(3, 3)[:2, :2]/65536.
                        if not np.allclose(matrix @ matrix.T, np.eye(2), atol=1e-4) or np.linalg.det(matrix) <= 0:
                            raise ValueError('unsupported reflected/sheared display matrix')
                image = frame.to_image().convert('RGB')
                if quarter % 4:
                    image = image.rotate(quarter*90, expand=True)
                if list(image.size[::-1]) != list(source_hw):
                    raise ValueError('decoded display dimensions differ from geometry source')
                images.append(image)
                timestamps.append(float(timestamp-first_pts))
                rotations.append(rotation)
            if index >= requested[-1]:
                break
    if len(images) != len(requested):
        raise ValueError('RGB video ended before requested source frame')
    return DecodedFrames(images, np.asarray(requested, np.int64), np.asarray(timestamps, np.float64),
                         {'decoder': f'pyav-{av.__version__}-sequential-pts-v1',
                          'pts_origin_s': float(first_pts), 'rotation_degrees': rotations})


def decode_video_frames_seek(path, frame_indices, *, source_hw):
    """Keyframe-seek variant of decode_video_frames with an exactness guard.

    Seeks to the keyframe before the first requested frame and derives each frame's
    source index from its PTS on the stream's constant frame grid. If the stream is
    not exactly on that grid, or the seek lands after the first requested frame, it
    falls back to the sequential reference. Returned frames/timestamps/rotations are
    identical to decode_video_frames (only metadata['decoder'] differs).
    """
    import av

    requested = [int(i) for i in frame_indices]
    if not requested or requested[0] < 0 or any(b <= a for a, b in zip(requested, requested[1:])):
        raise ValueError('decoder requires strictly increasing source indices')
    if requested[0] == 0:
        return decode_video_frames(path, requested, source_hw=source_hw)
    with av.open(str(path)) as container:
        if not container.streams.video:
            raise ValueError('RGB file has no video stream')
        stream = container.streams.video[0]
        stream.thread_type = 'SLICE'
        stream.codec_context.thread_count = 1
        rate = stream.average_rate
        if rate is None or rate <= 0:
            return decode_video_frames(path, requested, source_hw=source_hw)
        # Packet-level (no decode) proof that presentation order has no gaps up to the
        # last requested frame, so PTS-derived indices equal sequential decode counts.
        tb = stream.time_base
        pts = []
        for packet in container.demux(stream):
            if packet.pts is None:
                if packet.size == 0:
                    continue
                return decode_video_frames(path, requested, source_hw=source_hw)
            pts.append(packet.pts)
            if len(pts) >= requested[-1] + 32:
                break
        pts.sort()
        step = 1 / Fraction(rate)
        first_pts = Fraction(pts[0]) * tb if pts else None
        grid = [(Fraction(p) * tb - first_pts) / step for p in pts[:requested[-1] + 1]]
        if len(grid) < requested[-1] + 1 or grid != list(range(len(grid))):
            return decode_video_frames(path, requested, source_hw=source_hw)
        target = first_pts + requested[0] * step
        container.seek(int((target - step) / tb), stream=stream, backward=True, any_frame=False)
        selected = set(requested)
        images, timestamps, rotations, previous = [], [], [], None
        for frame in container.decode(stream):
            if frame.pts is None:
                raise ValueError('decoded RGB frame has no PTS/time base')
            timestamp = Fraction(frame.pts) * frame.time_base
            position = (timestamp - first_pts) / step
            if position.denominator != 1 or (previous is not None and timestamp <= previous):
                return decode_video_frames(path, requested, source_hw=source_hw)
            if previous is None and position > requested[0]:
                return decode_video_frames(path, requested, source_hw=source_hw)
            previous = timestamp
            index = int(position)
            if index in selected:
                rotation = float(frame.rotation)
                quarter = round(rotation/90)
                if abs(rotation-quarter*90) > 1e-4:
                    raise ValueError('unsupported non-right-angle video rotation')
                for side in frame.side_data:
                    if side.type.name == 'DISPLAYMATRIX':
                        matrix = np.frombuffer(bytes(side), dtype=np.int32).reshape(3, 3)[:2, :2]/65536.
                        if not np.allclose(matrix @ matrix.T, np.eye(2), atol=1e-4) or np.linalg.det(matrix) <= 0:
                            raise ValueError('unsupported reflected/sheared display matrix')
                image = frame.to_image().convert('RGB')
                if quarter % 4:
                    image = image.rotate(quarter*90, expand=True)
                if list(image.size[::-1]) != list(source_hw):
                    raise ValueError('decoded display dimensions differ from geometry source')
                images.append(image)
                timestamps.append(float(timestamp-first_pts))
                rotations.append(rotation)
            if index >= requested[-1]:
                break
    if len(images) != len(requested):
        return decode_video_frames(path, requested, source_hw=source_hw)
    return DecodedFrames(images, np.asarray(requested, np.int64), np.asarray(timestamps, np.float64),
                         {'decoder': f'pyav-{av.__version__}-keyframe-seek-pts-v1',
                          'pts_origin_s': float(first_pts), 'rotation_degrees': rotations})


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _integer(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 0:
        raise ValueError(f'{name} must be a nonnegative integer')
    return int(value)


def _mask_box(rle, reader):
    """Source RLE -> fixed crop/resize -> input mask -> half-open visible box."""
    if rle is None:
        return np.zeros(4, np.float32), False, False
    from pycocotools import mask as mask_utils

    if not isinstance(rle, dict) or list(rle.get('size', [])) != reader.rgb_spec['source_hw']:
        raise ValueError('manual RLE dimensions differ from source RGB')
    encoded = dict(rle)
    if isinstance(encoded.get('counts'), list):
        encoded = mask_utils.frPyObjects(encoded, *reader.rgb_spec['source_hw'])
    mask = mask_utils.decode(encoded)
    if mask.ndim != 2:
        raise ValueError('expected one RLE mask per object/frame')
    saved_h, saved_w = reader.rgb_spec['saved_hw']
    image = Image.fromarray((mask > 0).astype(np.uint8)).crop(reader.rgb_spec['crop_xyxy'])
    image = image.resize((saved_w, saved_h), Image.Resampling.NEAREST)
    tensor = torch.from_numpy(np.array(image, dtype=np.float32, copy=True))[None, None]
    spec = reader.contract['preprocessing']
    resized = F.interpolate(tensor, size=spec['resized_hw'], mode='nearest')[0, 0].numpy()
    ys, xs = np.nonzero(resized)
    if not len(xs):
        return np.zeros(4, np.float32), True, False
    left, _, top, _ = spec['padding']
    box = np.array([xs.min()+left, ys.min()+top, xs.max()+1+left, ys.max()+1+top], np.float32)
    return box, True, True


def _resized_rgb_tensor(image, reader):
    saved = reader.align_rgb(image)
    tensor = torch.from_numpy(np.array(saved, dtype=np.float32, copy=True)).permute(2, 0, 1)[None]/255.
    spec = reader.contract['preprocessing']
    tensor = F.interpolate(tensor, size=spec['resized_hw'], mode='bilinear', align_corners=False, antialias=False)
    return tensor[0]


def apply_sam_photometric(images, seed):
    """Call the pinned SAM recipe on unpadded RGB, restoring caller RNG states.

    SAM's own transforms support float RGB tensors. We retain the exact fixed
    spatial resize without introducing a PIL quantization roundtrip. The RNG
    context only seeds the CPU generator, never a training model's CUDA RNG.
    """
    python_state = random.getstate()
    with torch.random.fork_rng(devices=[]):
        try:
            random.seed(seed)
            torch.random.default_generator.manual_seed(seed)
            from training.dataset import transforms as sam_transforms

            expected = Path(__file__).resolve().parents[2]/'third_party/sam3/training/dataset/transforms.py'
            if Path(sam_transforms.__file__).resolve() != expected.resolve():
                raise RuntimeError('photometric transforms must come from the pinned SAM dependency')
            datapoint = SimpleNamespace(frames=[SimpleNamespace(data=image, objects=[]) for image in images])
            for specification in PHOTOMETRIC_RECIPE:
                arguments = dict(specification)
                name = arguments.pop('transform')
                datapoint = getattr(sam_transforms, name)(**arguments)(datapoint)
            return [frame.data for frame in datapoint.frames]
        finally:
            random.setstate(python_state)


def prepare_clip_images(images, reader, *, photometric=False, seed=0):
    """Apply only fixed geometry and optional SAM photometry, then normalize/pad."""
    resized = [_resized_rgb_tensor(image, reader) for image in images]
    if photometric:
        resized = apply_sam_photometric(resized, seed)
    # Never jitter padding. V1 retains its original zero fill; V2 matches
    # WildDet's ImageNet-zero padding converted into SAM coordinates.
    spec = reader.contract['preprocessing']
    normalized = []
    for image in resized:
        rgb = (image-.5)/.5
        if 'rgb_padding_sam' in spec:
            fill = rgb.new_tensor(spec['rgb_padding_sam'])[:, None, None]
            rgb = F.pad(rgb-fill, spec['padding'])+fill
        else:
            rgb = F.pad(rgb, spec['padding'])
        normalized.append(rgb)
    return torch.stack(normalized)


def depth_dropout_mask(length, rng, enabled):
    """One reproducible 50/25/25 decision; the model must use dropout=0."""
    drop = np.zeros(length, dtype=bool)
    if not enabled:
        return drop, 'disabled'
    choice = rng.random()
    if choice < .5:
        return drop, 'keep'
    if choice < .75:
        drop[:] = True
        return drop, 'whole_clip'
    gap = int(rng.integers(1, max(length, 2)))
    start = int(rng.integers(0, length-gap+1))
    drop[start:start+gap] = True
    return drop, 'contiguous_gap'


def _camera_target(row):
    target = np.array([0, 0, 1, 1, 1, 1, 1, 0, 0, 0], np.float32)
    valid = np.zeros(4, bool)
    box = row.get('box_3d', {})
    if box.get('units') != 'meters' or box.get('coordinate_system') != 'opencv_camera_x_right_y_down_z_forward':
        raise ValueError('3D target must use metric OpenCV camera coordinates')
    center = np.asarray(box.get('center_xyz', [np.nan]*3), dtype=np.float64)
    dims = np.asarray(box.get('dims_wlh', [np.nan]*3), dtype=np.float64)
    quat = np.asarray(box.get('quat_wxyz', [np.nan]*4), dtype=np.float64)
    if center.shape != (3,) or dims.shape != (3,) or quat.shape != (4,):
        raise ValueError('malformed decoded 3D box components')
    valid[1] = np.isfinite(center[2]) and center[2] > 0
    valid[0] = valid[1] and np.isfinite(center).all()
    if valid[1]:
        target[2] = center[2]
    if valid[0]:
        target[:3] = center
    valid[2] = np.isfinite(dims).all() and np.all(dims > 0)
    if valid[2]:
        target[3:6] = dims  # JSON is already WLH; do not reorder like NPZ LHW.
    norm = np.linalg.norm(quat)
    valid[3] = np.isfinite(quat).all() and np.isfinite(norm) and abs(norm-1) <= 1e-3
    if valid[3]:
        target[6:] = quat/norm
    specified = row.get('valid3d_components')
    if specified is not None:
        specified = np.asarray(specified)
        if specified.shape != (4,) or specified.dtype != np.bool_:
            raise ValueError('valid3d_components must be four booleans')
        valid &= specified
    return target, valid
