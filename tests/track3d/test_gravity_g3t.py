"""wt3d.gravity with G3T: per-frame camera downs -> one world gravity per video (estimator faked; no weights)."""
import math

import numpy as np

from wilddet3d.wt3d import gravity as G


def ry(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rx(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


class Video:
    def __init__(self, F=30):
        self.num_frames = F
        pose = np.tile(np.eye(4), (F, 1, 1))
        pose[:, :3, :3] = [ry(0.05 * t) @ rx(-0.6 + 0.02 * t) for t in range(F)]   # camera looks down, pans
        self.arrays = dict(world_from_camera=pose)


class FakeEstimator:
    """Returns the true down in each camera; frames listed in ``wrong`` are tipped 80 deg (a GeoCalib-like miss)."""
    def __init__(self, video, down_world, wrong=()):
        self.v, self.d, self.wrong, self.rows = video, np.asarray(down_world, float), set(wrong), None

    def frames(self, images, prepared=False):
        out = G.down_in_camera(self.v.arrays['world_from_camera'][self.rows], self.d)
        for i, r in enumerate(self.rows):
            if r in self.wrong:
                out[i] = rx(math.radians(80)) @ out[i]
        return out


def run(video, est, count, monkeypatch):
    import wilddet3d.wt3d.frames as FR
    rows = G.frame_rows(video, count)
    est.rows = rows
    monkeypatch.setattr(FR, 'load_frames', lambda v, r, root=None: [np.zeros((4, 6, 3), np.uint8)] * len(r))
    return G.video_gravity(video, est, count=count)


def test_world_gravity_recovered_and_recorded(monkeypatch):
    v = Video()
    down = np.array([0.1, 0.9, 0.2]); down /= np.linalg.norm(down)
    r = run(v, FakeEstimator(v, down), 24, monkeypatch)
    assert r['method'] == G.METHOD and len(r['frames']) == 24 and len(r['per_frame_down_cam']) == 24
    assert np.degrees(np.arccos(np.clip(np.dot(r['down_world'], down), -1, 1))) < 1e-6
    assert r['spread_max_deg'] < 1e-6 and r['inliers'] == 24
    G.check_record(dict(r, video_id='v'))


def test_a_minority_of_wrong_frames_is_rejected(monkeypatch):
    v = Video()
    rows = G.frame_rows(v, 24)
    r = run(v, FakeEstimator(v, [0, 1, 0], wrong=rows[:5]), 24, monkeypatch)
    assert np.degrees(np.arccos(np.clip(r['down_world'][1], -1, 1))) < 1e-6
    assert r['inliers'] == 19 and r['spread_max_deg'] > 70          # the misses stay visible in the record


def test_down_in_camera_is_the_inverse_rotation():
    v = Video(3)
    d = G.down_in_camera(v.arrays['world_from_camera'], [0, 1, 0])
    back = np.einsum('fij,fj->fi', v.arrays['world_from_camera'][:, :3, :3], d)
    assert np.allclose(back, [0, 1, 0])


def test_prep_frame_pads_to_a_centred_black_square():
    im = np.full((100, 200, 3), 255, np.uint8)
    out = G.prep_frame(im)
    assert out.shape == (1024, 1024, 3) and out[0, 512].max() == 0 and out[512, 512].min() == 255
