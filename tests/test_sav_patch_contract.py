"""Independent contract fixtures; no exporter is used to produce expected K."""
import gzip
import io
import json
import tarfile

import numpy as np
import pytest

from wilddet3d.data.patch_depth_cache import FORMAT, preprocessing_spec
from wilddet3d.data.sav_patch_video import SavPatchVideo


def write_cache(path, *, source_hw=(32, 32), saved_hw=(512, 512), indices=(0, 8),
                rows=(), mutate=None, trajectory=None, video_id='v0', source_count=17):
    spec = preprocessing_spec(saved_hw)
    n = len(indices)
    left, right, top, bottom = spec['padding']
    # Analytic intersection of each 14x14 cell with the non-padding rectangle.
    counts = np.array([[max(0, min(14*(y+1), 1008-bottom)-max(14*y, top))*
                        max(0, min(14*(x+1), 1008-right)-max(14*x, left))
                        for x in range(72)] for y in range(72)], np.uint8)
    depth = np.where(counts > 0, 7., -1.).astype(np.float32)
    k = np.array([[400., 0, saved_hw[1]/2], [0, 410., saved_hw[0]/2], [0, 0, 1]], np.float32)
    rh, rw = spec['resized_hw']
    affine = np.array([[rw/saved_hw[1], 0, left], [0, rh/saved_hw[0], top], [0, 0, 1]], np.float64)
    arrays = dict(depth_m=np.repeat(depth[None], n, 0), valid_counts=np.repeat(counts[None], n, 0),
                  source_frame_indices=np.array(indices, np.int64),
                  intrinsics_saved=np.repeat(k[None], n, 0),
                  intrinsics_1008=np.repeat((affine@k).astype(np.float32)[None], n, 0),
                  poses_c2w_metric=np.repeat(np.eye(4, dtype=np.float32)[None], n, 0))
    contract = dict(format=FORMAT, video_id=video_id, frames=n, source_hw=list(source_hw),
                    source_fps=24, depth_units='camera_z_meters', depth_dtype='float32',
                    depth_scale_applied_once=3.7, pose_translation_scale_applied_once=3.7,
                    preprocessing=spec)
    if mutate:
        mutate(contract, arrays)
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **arrays)
    members = {'cache.json': json.dumps(contract).encode(), 'patch_depth.npz': buffer.getvalue(),
               'geometry_meta.json': json.dumps({'source_frame_count_at_24fps': source_count}).encode(),
               'predictions.jsonl.gz': gzip.compress(b''.join((json.dumps(r)+'\n').encode() for r in rows))}
    if trajectory is not None:
        buffer = io.BytesIO()
        np.savez_compressed(buffer, **trajectory)
        members['trajectories/0.npz'] = buffer.getvalue()
    with tarfile.open(path, 'w') as tar:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return path


@pytest.mark.parametrize('damage,match', [
    ('unsigned_index', 'source frame mapping'), ('zero_focal', 'focal'),
    ('skew', 'zero-skew'), ('k_transform', 'saved camera'),
    ('reflection', 'SO\\(3\\)'), ('pose_bottom', 'homogeneous'),
    ('units', 'units'), ('padding', 'preprocessing'),
    ('scale', 'scales disagree'), ('outside_frame', 'outside video'),
    ('padding_depth', 'coverage extends'),
])
def test_reader_rejects_corrupt_contract(tmp_path, damage, match):
    def mutate(c, a):
        if damage == 'unsigned_index': a['source_frame_indices'] = np.array([8, 0], np.uint32)
        elif damage == 'zero_focal': a['intrinsics_saved'][:, 0, 0] = 0
        elif damage == 'skew': a['intrinsics_saved'][:, 0, 1] = 1
        elif damage == 'k_transform': a['intrinsics_1008'][:, 0, 2] += 1
        elif damage == 'reflection': a['poses_c2w_metric'][:, 0, 0] = -1
        elif damage == 'pose_bottom': a['poses_c2w_metric'][:, 3, 0] = 1
        elif damage == 'units': c['depth_units'] = 'millimeters'
        elif damage == 'padding': c['preprocessing']['padding'] = [223, 222, 0, 0]
        elif damage == 'scale': c['pose_translation_scale_applied_once'] = 1
        elif damage == 'outside_frame': a['source_frame_indices'][-1] = 17
        elif damage == 'padding_depth':
            a['valid_counts'][:, 0, 0] = 196
            a['depth_m'][:, 0, 0] = 7
    path = write_cache(tmp_path/'test.tar', source_hw=(848, 480), saved_hw=(688, 384), mutate=mutate)
    with pytest.raises(ValueError, match=match):
        SavPatchVideo(path)


def test_odd_padding_coverage_and_intrinsics_have_analytic_oracle(tmp_path):
    reader = SavPatchVideo(write_cache(tmp_path/'test.tar', source_hw=(848, 480), saved_hw=(688, 384)))
    obs = reader.observation(0)
    assert reader.contract['preprocessing']['padding'] == [222, 223, 0, 0]
    assert obs['depth_coverage'][0, 15] == np.float32(28/196)
    assert obs['depth_coverage'][0, 56] == np.float32(14/196)
    assert np.all(obs['depth_patch'][obs['depth_coverage'] > 0] == 7)
    assert reader.observation(4) is None
    assert not obs['depth_patch'].flags.writeable
    # Projection commutes with the independent anisotropic affine.
    point = np.array([.3, -.2, 2.], np.float64)
    saved = np.array([[400, 0, 192], [0, 410, 344], [0, 0, 1]], np.float64)@point
    expected = np.array([saved[0]/saved[2]*(563/384)+222, saved[1]/saved[2]*(1008/688)])
    projected = obs['intrinsics'].astype(np.float64)@point
    np.testing.assert_allclose(projected[:2]/projected[2], expected, atol=1e-4, rtol=0)


def _trajectory():
    # 90 degrees about z, non-equal local L,H,W lengths, translated center.
    rotation = np.array([[0., -1, 0], [1, 0, 0], [0, 0, 1]])
    corners = np.array([[2-y, 3+x, 6+z] for x in (-2, 2) for y in (-1, 1) for z in (-3, 3)])
    return dict(frame_index=np.array([0]), center=np.array([[2., 3, 6]]),
                dims=np.array([[4., 2, 6]]), R=rotation[None],
                quat_wxyz=np.array([[np.sqrt(.5), 0, 0, np.sqrt(.5)]]), corners_world=corners[None])


@pytest.mark.parametrize('damage', ['quaternion', 'corners', 'unsigned_index'])
def test_trajectory_cannot_pass_with_inconsistent_representations(tmp_path, damage):
    trajectory = _trajectory()
    if damage == 'quaternion': trajectory['quat_wxyz'][:] = [1, 0, 0, 0]
    elif damage == 'corners': trajectory['corners_world'][:] = 0
    else: trajectory['frame_index'] = np.array([3, 0], np.uint32)
    reader = SavPatchVideo(write_cache(tmp_path/'test.tar', trajectory=trajectory))
    with pytest.raises(ValueError, match='mismatch|frame order'):
        reader.trajectory(0)


def test_trajectory_accepts_quaternion_sign_and_corner_permutation(tmp_path):
    trajectory = _trajectory()
    trajectory['quat_wxyz'] *= -1
    trajectory['corners_world'] = trajectory['corners_world'][:, ::-1].copy()
    reader = SavPatchVideo(write_cache(tmp_path/'test.tar', trajectory=trajectory))
    result = reader.trajectory(0)
    np.testing.assert_array_equal(result['dims'], [[4, 2, 6]])
