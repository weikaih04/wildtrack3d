"""SA-V label-package naming flips (wilddet3d/wt3d/flips.py) on synthetic tracks."""
import numpy as np
from scipy.spatial.transform import Rotation

from wilddet3d.wt3d import flips as FL


def yaw(deg):
    return Rotation.from_euler('y', deg, degrees=True).as_matrix()   # local y = height (down)


def spin(T, start, a, b, end_deg):
    """Yaw sequence: constant until a, linear spin to end_deg at b, constant after."""
    out = np.full(T, float(start))
    for t in range(T):
        if a < t < b:
            out[t] = start + end_deg * (t - a) / (b - a)
        elif t >= b:
            out[t] = start + end_deg
    return out


def track(yaws, ext):
    R = np.stack([yaw(d) for d in yaws])
    return np.arange(len(yaws)), R, np.repeat(np.asarray(ext, float)[None], len(yaws), 0)


def same_corners(R, ext, G):
    """Renamed boxes equal the labelled boxes (corner sets, order-free)."""
    for t in range(len(R)):
        a, b = FL.corners(*FL.rename(R[t], ext[t], G[t])), FL.corners(R[t], ext[t])
        if np.linalg.norm(a[:, None] - b[None], axis=-1).min(1).max() > 1e-9:
            return False
    return True


def one_spin_renamed(out, R, spin_end):
    """One episode inside the window; transition = its open interval; after the spin the track naming
    equals the start (the window opens up to WINDOW frames before the label reaches the other naming)."""
    (a, b, deg), = out['episodes']
    assert deg > FL.TURN_DEG and 0 < b - a <= FL.WINDOW and b <= spin_end
    t = np.arange(len(R))
    assert np.array_equal(out['transition'], (t > a) & (t < b))
    named = np.einsum('tij,tjk->tik', R, out['G'])
    assert max(FL.geodesic_deg(named[0], named[t]) for t in range(spin_end, len(R))) < 1e-3


def test_every_naming_is_the_same_box():
    R, ext = yaw(30), np.array([0.4, 0.2, 0.1])
    assert len(FL.PERMS) == 24 and np.allclose(FL.PERMS[0], np.eye(3))
    for G in FL.PERMS:
        assert FL.same_box(R, ext, *FL.rename(R, ext, G))


def test_smoothed_90_spin_of_a_square_box_is_renamed():
    """The smoother spins a ~square footprint 90 deg (W and L swapped at the end): fake turn."""
    yaws = spin(80, 10, 20, 40, 90)
    frames, R, ext = track(yaws, [0.30, 0.8, 0.28])
    ext[40:] = ext[40:, [2, 1, 0]]                      # end naming swaps L and W
    out = FL.name_track(frames, R, ext)
    one_spin_renamed(out, R, spin_end=40)
    # renaming never moves the box
    assert same_corners(R, ext, out['G'])


def test_180_flip_is_renamed_whatever_the_aspect():
    frames, R, ext = track(spin(60, 0, 10, 30, 180), [0.9, 0.3, 0.1])
    out = FL.name_track(frames, R, ext)
    one_spin_renamed(out, R, spin_end=30)


def test_real_turn_of_an_oblong_box_is_kept():
    """An oblong box turning 90 deg ends as a different physical box: not a naming flip."""
    frames, R, ext = track(spin(60, 0, 10, 30, 90), [0.9, 0.3, 0.2])
    out = FL.name_track(frames, R, ext)
    assert out['episodes'] == [] and not out['transition'].any()
    assert np.allclose(out['G'], np.eye(3))


def test_slow_turn_is_not_a_flip():
    frames, R, ext = track(spin(120, 0, 10, 100, 180), [0.3, 0.8, 0.29])   # 180 deg over 3.75 s
    out = FL.name_track(frames, R, ext)
    assert out['episodes'] == []


def test_one_frame_naming_jump_is_unwrapped():
    frames, R, ext = track(np.full(10, 20.0), [0.4, 0.8, 0.2])
    G = FL.PERMS[5]
    R[4], ext[4] = FL.rename(R[4], ext[4], G)
    out = FL.name_track(frames, R, ext)
    named = np.einsum('tij,tjk->tik', R, out['G'])
    assert max(FL.geodesic_deg(named[0], n) for n in named) < 1e-3
    assert out['episodes'] == [] and not out['transition'].any()


def test_gap_with_a_turn_starts_a_segment_and_blocks_detection():
    yaws = np.r_[np.zeros(10), np.full(10, 45.0)]           # 45 deg: no naming is within GAP_DEG
    frames = np.r_[np.arange(10), np.arange(30, 40)]          # object unseen for 20 frames
    R = np.stack([yaw(d) for d in yaws])
    out = FL.name_track(frames, R, np.tile([0.9, 0.3, 0.2], (20, 1)))
    assert out['gap_breaks'] == 1 and out['segment'][-1] == 1 and out['episodes'] == []


def test_window_scales_with_fps():
    """15 fps track (DROID): a 20-frame spin (1.3 s) is a flip only with a window that covers it."""
    frames, R, ext = track(spin(60, 0, 10, 30, 180), [0.9, 0.3, 0.1])
    assert FL.name_track(frames, R, ext, window=15)['episodes'] == []
    assert len(FL.name_track(frames, R, ext, window=24)['episodes']) == 1


def test_posevideo_flip_rename_keeps_boxes_and_gates_the_spin():
    """posevideo_common.flip_rename on WT3D arrays: camera-frame boxes renamed (same corners), spin -> rotation_valid False."""
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'scripts/data_prep/wt3d'))
    import pytest
    C = pytest.importorskip('posevideo_common')   # converter helper, not shipped on the release branch
    T = 40
    _, Rw, ext = track(spin(T, 10, 10, 22, 90), [0.30, 0.8, 0.28])
    ext[22:] = ext[22:, [2, 1, 0]]
    cam = yaw(30) @ Rotation.from_euler('x', 20, degrees=True).as_matrix()     # world_from_camera rotation
    wfc = np.repeat(np.eye(4)[None], T, 0)
    wfc[:, :3, :3] = cam
    R_cam = np.einsum('ij,tjk->tik', cam.T, Rw)[:, None].astype(np.float32)
    dims = ext[:, ::-1][:, None].astype(np.float32)                              # stored [W, H, L]
    arrays = dict(R_cam=R_cam.copy(), dimensions=dims.copy(), valid3D=np.ones((T, 1), bool),
                  rotation_valid=np.ones((T, 1), bool), frame_index=np.arange(T), world_from_camera=wfc)
    st = C.flip_rename(arrays, fps=15)
    assert st['flip_episodes'] == 1 and st['flip_transition_frames'] > 0
    assert (~arrays['rotation_valid'][:, 0]).sum() == st['flip_transition_frames']
    for t in range(T):
        a = FL.corners(arrays['R_cam'][t, 0].astype(float), arrays['dimensions'][t, 0, ::-1].astype(float))
        b = FL.corners(R_cam[t, 0].astype(float), dims[t, 0, ::-1].astype(float))
        assert np.linalg.norm(a[:, None] - b[None], axis=-1).min(1).max() < 1e-5
    Rn = np.einsum('ij,tjk->tik', cam, arrays['R_cam'][:, 0].astype(float))
    assert FL.geodesic_deg(Rn[0], Rn[-1]) < 1e-3


def test_flip_rename_then_rotation_continuity_keeps_every_box():
    """rotation_continuity after flip_rename: the renamed frames have permuted dims, so the box symmetries must come
    from each frame's own size (frame-0 symmetries turned renamed boxes by 90 deg, found on DROID 2026-10-25)."""
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'scripts/data_prep/wt3d'))
    import pytest
    C = pytest.importorskip('posevideo_common')   # converter helper, not shipped on the release branch
    T = 40
    _, Rw, ext = track(spin(T, 10, 10, 22, 90), [0.2481, 0.0579, 0.2476])   # W ~ L: 90 deg about H is a symmetry
    ext[22:] = ext[22:, [2, 1, 0]]
    R_cam = Rw[:, None].astype(np.float32)
    dims = ext[:, ::-1][:, None].astype(np.float32)
    arrays = dict(R_cam=R_cam.copy(), dimensions=dims.copy(), valid3D=np.ones((T, 1), bool),
                  rotation_valid=np.ones((T, 1), bool), frame_index=np.arange(T),
                  world_from_camera=np.repeat(np.eye(4)[None], T, 0))
    C.flip_rename(arrays, fps=15)
    # force a naming whose equal extents differ from frame 0's: rename the tail so H is now an equal pair
    G = FL.PERMS[[k for k in range(24) if abs(FL.PERMS[k][1, 1]) < .5][0]]
    for t in range(25, T):
        R, e = FL.rename(arrays['R_cam'][t, 0].astype(float), arrays['dimensions'][t, 0, ::-1].astype(float), G)
        arrays['R_cam'][t, 0], arrays['dimensions'][t, 0] = R, e[::-1]
    before = [FL.corners(arrays['R_cam'][t, 0].astype(float), arrays['dimensions'][t, 0, ::-1].astype(float)) for t in range(T)]
    C.rotation_continuity(arrays)
    for t in range(T):
        a = FL.corners(arrays['R_cam'][t, 0].astype(float), arrays['dimensions'][t, 0, ::-1].astype(float))
        # < 2 mm: the 2 % near-equal-extent 90 deg symmetry moves corners by the extent difference only
        assert np.linalg.norm(a[:, None] - before[t][None], axis=-1).min(1).max() < 2e-3
