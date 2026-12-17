"""Pseudo-label jump repair: wrongly turned stretches and visible-part sizes lose supervision, values stay."""
import numpy as np
import pytest

pytest.importorskip('scipy')

from wilddet3d.wt3d import jumps as J
from wilddet3d.wt3d import schema as S


def rot_y(deg):
    a = np.radians(deg)
    return np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])


def make_track(F=20, W=640, H=480):
    a = S.empty_track_arrays(F, 1)
    a['frame_index'] = np.arange(F)*4
    a['world_from_camera'] = np.broadcast_to(np.eye(4, dtype=np.float32), (F, 4, 4)).copy()
    a['valid3D'][:] = True
    a['valid3D_components'][:] = True
    a['rotation_valid'] = np.ones((F, 1), bool)
    a['presence'][:] = S.PRESENT
    a['center_cam'][:, 0] = [0, 0, 5]
    a['dimensions'][:, 0] = [1.0, 1.5, 2.0]
    a['R_cam'][:, 0] = rot_y(10)
    a['bbox2D_tight'][:, 0] = [200, 150, 400, 330]
    for name in ('bbox2D_proj', 'bbox2D_trunc'):
        a[name][:, 0] = [190, 140, 410, 340]
    a['truncation'][:] = 0
    return a, W, H


def test_turned_start_stretch_loses_rotation_and_size_only():
    a, W, H = make_track()
    a['R_cam'][:4, 0] = rot_y(100)          # first 4 frames face sideways, then snap by 90 deg
    a['dimensions'][:4, 0] = [2.0, 1.5, 1.0]
    before = {k: a[k].copy() for k in ('center_cam', 'dimensions', 'R_cam')}
    counts = J.repair(a, W, H)
    assert counts['turned_frames'] == 4 and counts['size_frames'] == 0
    assert not a['rotation_valid'][:4, 0].any() and a['rotation_valid'][4:, 0].all()
    assert not a['valid3D_components'][:4, 0, 2].any() and a['valid3D_components'][:4, 0, :2].all()
    assert not a['valid3D'][:4, 0].any() and a['valid3D'][4:, 0].all()
    assert (a['bbox2D_proj'][:4, 0] == -1).all()
    for k, v in before.items():
        np.testing.assert_array_equal(a[k], v)


def test_box_cut_by_edge_shrinks_and_loses_3d():
    a, W, H = make_track()
    a['dimensions'][-2:, 0] = [0.2, 0.3, 0.4]     # visible-part box at the image edge
    a['bbox2D_tight'][-2:, 0] = [0, 150, 60, 330]
    counts = J.repair(a, W, H)
    assert counts['size_frames'] == 2 and counts['turned_frames'] == 0
    assert not a['valid3D_components'][-2:, 0].any() and a['valid3D'][:-2, 0].all()


def test_smooth_turn_and_camera_motion_untouched():
    a, W, H = make_track()
    a['R_cam'][:, 0] = np.stack([rot_y(10 + 9*t) for t in range(20)])   # 171 deg turn, 9 deg per frame
    a['world_from_camera'][:, :3, 3] = np.sin(np.arange(20))[:, None]*[1.0, 0, 0]    # shaking camera
    counts = J.repair(a, W, H)
    assert counts['turned_frames'] == 0 and counts['size_frames'] == 0
    assert a['valid3D'].all() and a['rotation_valid'].all()
