"""Read a verified SA-V export without unpacking or inventing missing depth."""
import gzip
import io
import json
import tarfile

import numpy as np

from .patch_depth_cache import FORMAT, preprocessing_spec, transform_intrinsics, vggt_rgb_spec


def validate_preprocessing(spec):
    """Validate the complete fixed-cache geometry, not just its output shape."""
    try:
        expected = preprocessing_spec(spec['source_hw'])
        for key, value in expected.items():
            if key == 'scale_xy':
                valid = np.allclose(spec[key], value, rtol=1e-7, atol=1e-9)
            else:
                valid = spec[key] == value
            if not valid:
                raise ValueError(f'invalid preprocessing {key}')
    except (KeyError, TypeError, ZeroDivisionError) as exc:
        raise ValueError('incomplete preprocessing contract') from exc
    return expected


def validate_intrinsics(intrinsics):
    """Only zero-skew OpenCV pinhole cameras are supported by this pipeline."""
    k = np.asarray(intrinsics)
    if k.shape[-2:] != (3, 3) or not np.isfinite(k).all():
        raise ValueError('invalid intrinsics shape/values')
    if np.any(k[..., (0, 1), (0, 1)] <= 0):
        raise ValueError('intrinsics require positive focal lengths')
    if not np.allclose(k[..., 2, :], [0, 0, 1], atol=1e-6, rtol=0):
        raise ValueError('invalid intrinsics homogeneous row')
    if not np.allclose(k[..., (0, 1), (1, 0)], 0, atol=1e-6, rtol=0):
        raise ValueError('intrinsics must be zero-skew pinhole cameras')


def quaternion_rotation(quaternion):
    """Unit wxyz quaternion -> local-to-frame rotation, in float64."""
    q = np.asarray(quaternion, dtype=np.float64)
    if q.shape[-1:] != (4,) or not np.isfinite(q).all():
        raise ValueError('invalid quaternion')
    norm = np.linalg.norm(q, axis=-1, keepdims=True)
    if not np.allclose(norm, 1., atol=1e-3, rtol=0):
        raise ValueError('quaternion must have unit norm')
    w, x, y, z = np.moveaxis(q / norm, -1, 0)
    return np.stack((1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w),
                     2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w),
                     2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)), axis=-1).reshape(q.shape[:-1]+(3, 3))


class SavPatchVideo:
    def __init__(self, path):
        self.path = path
        with tarfile.open(path) as tar:
            self.contract = json.load(tar.extractfile('cache.json'))
            if self.contract['format'] != FORMAT:
                raise ValueError('unsupported patch cache format')
            c = self.contract
            validate_preprocessing(c['preprocessing'])
            if c.get('depth_units') != 'camera_z_meters' or c.get('depth_dtype') != 'float32':
                raise ValueError('depth units/dtype contract must be camera_z_meters/float32')
            scales = [c.get(k) for k in ('depth_scale_applied_once', 'pose_translation_scale_applied_once')]
            if any(not isinstance(s, (int, float)) or not np.isfinite(s) or s <= 0 for s in scales):
                raise ValueError('missing/invalid metric scale application state')
            if not np.isclose(*scales, rtol=1e-5):
                raise ValueError('depth/pose metric scales disagree')
            self.rgb_spec = vggt_rgb_spec(c['source_hw'], c['preprocessing']['source_hw'])
            self.geometry_meta = (json.load(tar.extractfile('geometry_meta.json'))
                                  if 'geometry_meta.json' in tar.getnames() else {})
            with np.load(io.BytesIO(tar.extractfile('patch_depth.npz').read()), allow_pickle=False) as z:
                self.arrays = {k: z[k] for k in z.files}
        a = self.arrays
        n = c['frames']
        if isinstance(n, bool) or not isinstance(n, int) or n <= 0:
            raise ValueError('cache frame count must be a positive integer')
        if a['depth_m'].dtype != np.float32 or a['depth_m'].shape != (n, 72, 72):
            raise ValueError('depth must be FP32 [T,72,72]')
        counts = a['valid_counts']
        d = a['depth_m']
        if counts.dtype != np.uint8 or counts.shape != d.shape or np.any(counts > 196):
            raise ValueError('invalid patch coverage counts')
        left, right, top, bottom = c['preprocessing']['padding']
        starts = np.arange(72)*14
        nx = np.maximum(0, np.minimum(starts+14, 1008-right)-np.maximum(starts, left))
        ny = np.maximum(0, np.minimum(starts+14, 1008-bottom)-np.maximum(starts, top))
        if np.any(counts > ny[:, None]*nx[None, :]):
            raise ValueError('patch coverage extends into padding')
        if not np.isfinite(d).all() or np.any(d[counts == 0] != -1) or np.any(d[counts > 0] <= 0):
            raise ValueError('depth/coverage validity mismatch')
        index = a['source_frame_indices']
        # Adjacent comparisons avoid unsigned np.diff underflow accepting [3, 0].
        if index.shape != (n,) or index.dtype.kind not in 'iu' or np.any(index < 0) or np.any(index[1:] <= index[:-1]) or np.any(index > np.iinfo(np.int64).max):
            raise ValueError('invalid source frame mapping')
        source_count = self.geometry_meta.get('source_frame_count_at_24fps')
        if source_count is not None and (source_count <= 0 or np.any(index >= source_count)):
            raise ValueError('source frame mapping outside video')
        for key, shape in [('intrinsics_saved', (n, 3, 3)), ('intrinsics_1008', (n, 3, 3)), ('poses_c2w_metric', (n, 4, 4))]:
            if a[key].shape != shape or not np.isfinite(a[key]).all():
                raise ValueError(f'invalid camera array: {key}')
        validate_intrinsics(a['intrinsics_saved'])
        validate_intrinsics(a['intrinsics_1008'])
        expected_k = transform_intrinsics(a['intrinsics_saved'], c['preprocessing'])
        if not np.allclose(a['intrinsics_1008'], expected_k, rtol=1e-5, atol=1e-4):
            raise ValueError('intrinsics_1008 differs from saved camera/preprocessing')
        poses = a['poses_c2w_metric'].astype(np.float64)
        rotations = poses[:, :3, :3]
        if not np.allclose(poses[:, 3], [0, 0, 0, 1], atol=1e-6, rtol=0):
            raise ValueError('invalid pose homogeneous row')
        if not np.allclose(rotations @ rotations.transpose(0, 2, 1), np.eye(3), atol=1e-3, rtol=0) or not np.allclose(np.linalg.det(rotations), 1, atol=1e-3, rtol=0):
            raise ValueError('pose rotations must belong to SO(3)')
        self.slots = {int(frame): slot for slot, frame in enumerate(index)}
        for value in a.values():
            value.flags.writeable = False

    def observation(self, source_frame_index):
        """Missing source frames return None, never nearest-neighbor time fill.

        Values are already metric and pooled; do not scale or pool them again.
        Model tensor shape is [1,1,72,72] after two batch/channel dimensions.
        """
        if int(source_frame_index) != source_frame_index:
            raise ValueError('source frame index must be an integer')
        slot = self.slots.get(int(source_frame_index))
        if slot is None:
            return None
        a = self.arrays
        return dict(depth_patch=a['depth_m'][slot],
                    depth_coverage=a['valid_counts'][slot].astype(np.float32)/196,
                    intrinsics=a['intrinsics_1008'][slot],
                    pose_c2w=a['poses_c2w_metric'][slot], source_frame_index=int(source_frame_index))

    def annotations(self):
        with tarfile.open(self.path) as tar:
            with gzip.GzipFile(fileobj=tar.extractfile('predictions.jsonl.gz')) as stream:
                for line in stream:
                    yield json.loads(line)

    def trajectory(self, object_id):
        object_id = str(object_id)
        if not object_id.isdecimal():
            raise ValueError('invalid object ID')
        with tarfile.open(self.path) as tar:
            with np.load(io.BytesIO(tar.extractfile(f'trajectories/{object_id}.npz').read()), allow_pickle=False) as z:
                result = {k: z[k] for k in z.files}
        index = result['frame_index']
        if index.ndim != 1 or index.dtype.kind not in 'iu' or not len(index) or np.any(index < 0) or np.any(index[1:] <= index[:-1]):
            raise ValueError('invalid trajectory frame order/type')
        n = len(index)
        for key, shape in [('center', (n, 3)), ('dims', (n, 3)), ('R', (n, 3, 3)), ('quat_wxyz', (n, 4)), ('corners_world', (n, 8, 3))]:
            if result[key].shape != shape or not np.isfinite(result[key]).all():
                raise ValueError(f'invalid trajectory {key}')
        if np.any(result['dims'] <= 0):
            raise ValueError('nonpositive trajectory dimensions')
        rotation = quaternion_rotation(result['quat_wxyz'])
        if not np.allclose(rotation, result['R'], atol=1e-3, rtol=0):
            raise ValueError('trajectory quaternion/rotation mismatch')
        signs = np.array([(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])
        corners = (signs[None]*result['dims'][:, None]/2) @ rotation.transpose(0, 2, 1) + result['center'][:, None]
        distances = np.linalg.norm(corners[:, :, None]-result['corners_world'][:, None], axis=-1)
        tolerance = 1e-3 + 1e-5*np.linalg.norm(result['dims'], axis=-1)
        if np.any(distances.min(axis=1) > tolerance[:, None]) or np.any(distances.min(axis=2) > tolerance[:, None]):
            raise ValueError('trajectory corners/center/dimensions/rotation mismatch')
        return result

    def align_rgb(self, image):
        """PIL RGB frame -> saved geometry; apply the documented 1008 letterbox next.

        This reproduces the spatial crop and resize, not source JPEG artifacts.
        No random crop/resize may be applied after caching without recomputing depth.
        """
        from PIL import Image
        if list(image.size[::-1]) != self.rgb_spec['source_hw']:
            raise ValueError('RGB frame dimensions differ from source video')
        h, w = self.rgb_spec['saved_hw']
        return image.convert('RGB').crop(self.rgb_spec['crop_xyxy']).resize((w, h), Image.Resampling.BICUBIC)
