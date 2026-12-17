"""Gravity at the clip start (WT3D storage rule 2026-10-23).

Files store object-fixed tracks (axes named once per track). The loader names the axes at each
object's first clip frame like WildDet3D on a single image (height axis = the box axis closest to
gravity, pointing down; W <= L; yaw fold) and keeps that naming for the rest of the clip, so a
tumbling object turns continuously, also upside down, and any frame can start a clip.
"""
import json
import math

import numpy as np
import pytest
import torch

from wilddet3d.data import rotation_continuity as RC
from wilddet3d.eval.track3d.geometry import CUBE_GROUP
from wilddet3d.wt3d import boxes as B
from wilddet3d.wt3d import gravity as GV
from wilddet3d.wt3d import schema as S

WLH = np.array([0.2, 0.5, 0.3])            # loader order [W, L, H]


def rx(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def ry(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def random_rotation(rng):
    q = rng.normal(size=4)
    return RC.quat_to_matrix(q / np.linalg.norm(q))


def corners_wlh(R, wlh, center=(0., 0., 0.)):
    w, l, h = wlh
    return B.corners(np.asarray(center, float), np.array([w, h, l]), R)


def same_box(Ra, da, Rb, db, tol=1e-9):
    a, b = corners_wlh(Ra, da), corners_wlh(Rb, db)
    return np.linalg.norm(a[:, None] - b[None], axis=-1).min(1).max() < tol


def geo(Ra, Rb):
    return RC.geodesic_deg(Ra, Rb)


# ---------------------------------------------------------------- the 24 namings
@pytest.mark.parametrize('g', range(24))
def test_every_axis_naming_is_the_same_physical_box(g):
    rng = np.random.default_rng(g)
    R = random_rotation(rng)
    q, d = RC.apply_axes(RC.matrix_to_quat(R), WLH, CUBE_GROUP[g])
    assert same_box(R, WLH, RC.quat_to_matrix(q), d)


def test_apply_axes_generalises_the_height_axis_fold():
    rng = np.random.default_rng(1)
    q = RC.matrix_to_quat(random_rotation(rng))
    for k in range(4):
        qa, da = RC.apply_axes(q, WLH, RC.EQUIVALENCES[k])
        qb, db = RC.apply_equivalence(q, WLH, k)
        assert np.allclose(RC.quat_to_matrix(qa), RC.quat_to_matrix(qb)) and np.allclose(da, db)


# ---------------------------------------------------------------- one frame
@pytest.mark.parametrize('seed', range(40))
def test_gravity_anchor_gives_the_wilddet3d_single_image_label(seed):
    rng = np.random.default_rng(seed)
    R, down = random_rotation(rng), rng.normal(size=3)
    down /= np.linalg.norm(down)
    wlh = rng.uniform(0.1, 1.0, 3)
    G = RC.gravity_anchor(RC.matrix_to_quat(R), wlh, down)
    q, d = RC.apply_axes(RC.matrix_to_quat(R), wlh, G)
    Rn = RC.quat_to_matrix(q)
    assert same_box(R, wlh, Rn, d)
    # height axis = the box axis closest to gravity, pointing down
    assert Rn[:, 1] @ down >= np.abs(R.T @ down).max() - 1e-9 > 0
    assert d[0] <= d[1] + 1e-12                                     # W <= L
    assert RC.clip_start_equivalence(q, d) == 0                     # already the coder's canonical fold


def test_gravity_anchor_upright_box_is_unchanged_and_tipped_box_is_renamed():
    down = np.array([0., 1., 0.])                                    # level camera: gravity = +y
    q0 = RC.matrix_to_quat(ry(0.3))
    assert np.allclose(RC.gravity_anchor(q0, WLH, down), np.eye(3))
    tipped = ry(0.3) @ rx(np.radians(100))                           # tipped past 45 deg about local x
    G = RC.gravity_anchor(RC.matrix_to_quat(tipped), WLH, down)
    assert not np.allclose(np.abs(G[:, 1]), [0, 1, 0])              # another axis is the height now


# ---------------------------------------------------------------- storage rule
def test_track_relabel_names_axes_once():
    down = np.array([0., 0., -1.])                                   # world z up
    R_w = np.stack([rx(np.radians(a)) for a in range(0, 181, 15)])   # object tumbles about x
    valid = np.ones(len(R_w), bool)
    valid[0] = False
    Q, order, anchor = GV.track_relabel(R_w, down, valid)
    assert anchor == 1
    Q1, _ = GV.relabel_to_gravity(R_w[1], down)
    assert np.allclose(Q, Q1)
    per_frame, _ = GV.relabel_to_gravity(R_w, down)                  # what the old converters stored
    assert len({tuple(np.round(q, 6).ravel()) for q in per_frame}) > 1
    assert GV.track_relabel(R_w, down, np.zeros(len(R_w), bool))[2] == -1


# ---------------------------------------------------------------- clip folding (loader)
def tumbling_track(F=13, step_deg=15.):
    """World z up; the camera pans; the object tumbles about a horizontal axis (object-fixed axes)."""
    up = np.array([0., 0., 1.])
    cam_base = np.array([[1., 0, 0], [0, 0, -1], [0, 1, 0]])         # world_from_camera: cam y = world -z (down)
    R_wc = np.stack([rz(0.05 * t) @ cam_base @ rx(0.03 * t) for t in range(F)])
    R_wo = np.stack([ry(0.4) @ rx(np.radians(step_deg * t)) for t in range(F)])   # tumbles 0..180 deg
    Q0, _ = GV.relabel_to_gravity(R_wo[0], -up)
    R_cam = np.einsum('tji,tjk->tik', R_wc, R_wo @ Q0)               # stored, object-fixed
    return up, R_wc, R_cam


def boxes_tensor(R_cam, wlh=WLH):
    t = len(R_cam)
    box = torch.zeros(t, 1, 10, dtype=torch.float64)
    box[:, 0, 2] = 3.
    box[:, 0, 3:6] = torch.tensor(wlh)
    for i in range(t):
        box[i, 0, 6:] = torch.from_numpy(RC.matrix_to_quat(R_cam[i]))
    return box


@pytest.mark.parametrize('start', [0, 3, 6, 9])
def test_any_frame_can_start_a_clip(start):
    from wilddet3d.data.wt3d_clip import WT3DClipDataset
    up, R_wc, R_cam = tumbling_track()
    rows = list(range(start, start + 4))
    box = boxes_tensor(R_cam[rows])
    stored = box.clone()
    down = -np.einsum('tji,j->ti', R_wc[rows], up)
    policy = WT3DClipDataset._fold_rotations(box, torch.ones(4, 1, 4, dtype=torch.bool), down)
    assert policy == RC.GRAVITY_POLICY
    R = [RC.quat_to_matrix(box[i, 0, 6:].numpy()) for i in range(4)]
    d = [box[i, 0, 3:6].numpy() for i in range(4)]
    # first frame: the WildDet3D single-image label under this frame's gravity
    assert R[0][:, 1] @ down[0] >= np.abs(R[0].T @ down[0]).max() - 1e-9
    assert d[0][0] <= d[0][1] and RC.clip_start_equivalence(box[0, 0, 6:].numpy(), d[0]) == 0
    for i in range(4):
        # same physical box as stored, every frame
        assert same_box(RC.quat_to_matrix(stored[i, 0, 6:].numpy()), stored[i, 0, 3:6].numpy(), R[i], d[i])
        assert np.allclose(d[i], d[0])                               # one naming -> constant extents
    for i in range(1, 4):
        # continuous in the world: the true 15 deg tumble per frame, never a 90 deg label jump
        assert abs(geo(R_wc[rows[i - 1]] @ R[i - 1], R_wc[rows[i]] @ R[i]) - 15.) < 1e-6


def test_later_frames_follow_the_object_upside_down():
    from wilddet3d.data.wt3d_clip import WT3DClipDataset
    up, R_wc, R_cam = tumbling_track(F=13)
    rows = [0, 4, 8, 12]                                             # 0, 60, 120, 180 deg
    box = boxes_tensor(R_cam[rows])
    down = -np.einsum('tji,j->ti', R_wc[rows], up)
    WT3DClipDataset._fold_rotations(box, torch.ones(4, 1, 4, dtype=torch.bool), down)
    h = [RC.quat_to_matrix(box[i, 0, 6:].numpy())[:, 1] @ down[i] for i in range(4)]
    assert h[0] > 0.9 and h[2] < 0 and h[3] < -0.9                  # height axis ends pointing UP (box tilted 23 deg)


def test_clips_starting_upright_and_tipped_name_different_height_axes():
    from wilddet3d.data.wt3d_clip import WT3DClipDataset
    up, R_wc, R_cam = tumbling_track()
    heights = []
    for start in (0, 6):                                             # 0 deg vs 90 deg tipped
        rows = list(range(start, start + 3))
        box = boxes_tensor(R_cam[rows])
        down = -np.einsum('tji,j->ti', R_wc[rows], up)
        WT3DClipDataset._fold_rotations(box, torch.ones(3, 1, 4, dtype=torch.bool), down)
        R0 = RC.quat_to_matrix(box[0, 0, 6:].numpy())
        heights.append(np.argmax(np.abs(R_cam[start].T @ R0[:, 1])))  # stored axis used as height
        assert R0[:, 1] @ down[0] > 0.9                              # (the box is tilted 23 deg)
    assert heights[0] != heights[1]


def test_without_gravity_the_old_fold_is_kept():
    from wilddet3d.data.wt3d_clip import WT3DClipDataset
    _, _, R_cam = tumbling_track()
    box = boxes_tensor(R_cam[6:9])
    stored = box.clone()
    for down in (None, np.full((3, 3), np.nan)):
        b = box.clone()
        assert WT3DClipDataset._fold_rotations(b, torch.ones(3, 1, 4, dtype=torch.bool), down) == RC.POLICY
        R0, Rs = RC.quat_to_matrix(b[0, 0, 6:].numpy()), RC.quat_to_matrix(stored[0, 0, 6:].numpy())
        assert abs(abs(R0[:, 1] @ Rs[:, 1]) - 1) < 1e-9             # stored height axis kept


def test_gravity_down_from_pose_and_world_up():
    from wilddet3d.data.wt3d_clip import gravity_down
    up, R_wc, _ = tumbling_track(F=4)
    pose = np.tile(np.eye(4), (4, 1, 1))
    pose[:, :3, :3] = R_wc
    pose[2] = np.nan

    class V:
        meta = dict(camera=dict(gravity_world=(3 * up).tolist()))
        arrays = dict(world_from_camera=pose)
    d = gravity_down(V, [0, 1, 2])
    assert np.allclose(d[0], -R_wc[0].T @ up) and np.isnan(d[2]).all()
    V.meta = dict(camera=dict(gravity_world=None))
    assert gravity_down(V, [0]) is None


# ---------------------------------------------------------------- end to end through WT3DClipDataset
def tumbling_video(path, F=13):
    """One object tumbling in front of a panning camera, stored object-fixed, with pose and world gravity."""
    from PIL import Image
    H, W = 120, 160
    up, R_wc, R_cam = tumbling_track(F=F)
    a = S.empty_track_arrays(F, 1)
    K = np.array([[100., 0, 80], [0, 100., 60], [0, 0, 1]], np.float32)
    a['center_cam'][:, 0] = [0., 0., 3.]
    a['dimensions'][:, 0] = [WLH[0], WLH[2], WLH[1]]                 # [W, H, L]
    a['R_cam'][:, 0] = R_cam
    a['valid3D'][:] = True
    a['valid3D_components'][:] = True
    a['rotation_valid'] = np.ones((F, 1), bool)
    a['box3d_source'][:] = S.SOURCE['manual']
    proj, trunc, _ = B.box2d_from_3d(a['center_cam'], a['dimensions'], a['R_cam'], K, W, H)
    a['bbox2D_proj'], a['bbox2D_trunc'] = proj.astype(np.float32), trunc.astype(np.float32)
    a['presence'][:] = 1
    pose = np.tile(np.eye(4, dtype=np.float32), (F, 1, 1))
    pose[:, :3, :3] = R_wc
    frames = np.arange(F, dtype=np.int64)
    a.update(frame_index=frames, timestamp_s=frames / 10., K=K, world_from_camera=pose)
    frame_dir = path.parent / 'frames'
    frame_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for t in range(F):
        p = frame_dir / f'{t}.png'
        Image.fromarray(np.full((H, W, 3), 10 * t, np.uint8)).save(p)
        paths.append(str(p))
    a['frame_path'] = np.array(paths)
    meta = dict(schema=S.SCHEMA, schema_version=S.SCHEMA_VERSION, video_id='tumble', dataset='syn', split='train',
                license='test', gt_quality='synthetic',
                source=dict(kind='frames', width=W, height=H, native_fps=10., time_base='native_fps'),
                camera=dict(model='pinhole', undistorted=True, intrinsics='static', pose='world_from_camera',
                            gravity_world=up.tolist()),
                tracks=[dict(track_id=0, category_name='box', prompt=None)], modalities={},
                provenance=dict(converter='test'))
    info, _ = S.write_video(path, meta, a)
    S.write_index(path.parent.parent, [dict(info, path=f'videos/{path.name}')])
    return path.parent.parent, up, R_wc, R_cam


@pytest.mark.parametrize('gravity_anchor', [True, False])
def test_dataset_samples_follow_the_rule(tmp_path, gravity_anchor):
    pytest.importorskip('vis4d')
    from wilddet3d.data.wt3d_clip import WT3DClipDataset
    split, up, R_wc, R_cam = tumbling_video(tmp_path / 'syn' / 'train' / 'videos' / 'tumble.npz')
    ds = WT3DClipDataset([split], tmp_path, clip_length=4, random_start=True, gravity_anchor=gravity_anchor)
    starts = set()
    for epoch in range(12):
        ds.set_epoch(epoch)
        s = ds[0]
        rows = s['inputs']['source_frame_indices'].tolist()
        starts.add(rows[0])
        tg = s['targets']
        assert s['meta']['rotation_policy'] == (RC.GRAVITY_POLICY if gravity_anchor else RC.POLICY)
        assert tg['rotation_valid'].all()
        box = tg['boxes3d_cam'][:, 0].double().numpy()
        R = [RC.quat_to_matrix(b[6:]) for b in box]
        down0 = -R_wc[rows[0]].T @ up
        if gravity_anchor:
            assert R[0][:, 1] @ down0 >= np.abs(R_cam[rows[0]].T @ down0).max() - 1e-5
        for i in range(4):
            assert same_box(R_cam[rows[i]], WLH, R[i], box[i, 3:6], tol=1e-5)
        for i in range(1, 4):
            assert abs(geo(R_wc[rows[i - 1]] @ R[i - 1], R_wc[rows[i]] @ R[i]) - 15.) < 1e-3
    assert len(starts) > 3                                           # several different first frames


def test_policy_names_are_distinct():
    assert RC.GRAVITY_POLICY != RC.POLICY
    json.dumps([RC.GRAVITY_POLICY, RC.POLICY])


# ---------------------------------------------------------------- review fixes
def test_anchor_skips_a_rotation_invalid_first_frame():
    from wilddet3d.data.wt3d_clip import WT3DClipDataset
    up, R_wc, R_cam = tumbling_track()
    rows = [0, 1, 2]
    box = boxes_tensor(R_cam[rows])
    noisy = R_cam[0] @ rx(np.radians(100))                           # first rotation is a 100 deg outlier
    box[0, 0, 6:] = torch.from_numpy(RC.matrix_to_quat(noisy))
    valid = torch.tensor([[False], [True], [True]])
    down = -np.einsum('tji,j->ti', R_wc[rows], up)
    WT3DClipDataset._fold_rotations(box, torch.ones(3, 1, 4, dtype=torch.bool), down, valid)
    R1 = RC.quat_to_matrix(box[1, 0, 6:].numpy())
    assert R1[:, 1] @ down[1] >= np.abs(R_cam[1].T @ down[1]).max() - 1e-9   # anchored on frame 1


def test_per_frame_policy_gives_single_image_labels():
    from wilddet3d.data.wt3d_clip import WT3DClipDataset
    up, R_wc, R_cam = tumbling_track()
    rows = [0, 6, 12]
    box = boxes_tensor(R_cam[rows])
    down = -np.einsum('tji,j->ti', R_wc[rows], up)
    assert WT3DClipDataset._gravity_per_frame(box, torch.ones(3, 1, 4, dtype=torch.bool), down) == 'per_frame_gravity'
    for i in range(3):
        R = RC.quat_to_matrix(box[i, 0, 6:].numpy())
        assert R[:, 1] @ down[i] >= np.abs(R_cam[rows[i]].T @ down[i]).max() - 1e-9
    assert WT3DClipDataset._gravity_per_frame(box, torch.ones(3, 1, 4, dtype=torch.bool), None) == 'per_frame'


def test_per_frame_relabelled_files_are_refused_by_the_loader():
    GV.check_axis_naming(dict(dataset='kubric_movi', provenance={}))
    GV.check_axis_naming(dict(dataset='hoi4d', provenance=dict(axis_naming=GV.AXIS_NAMING)))
    with pytest.raises(ValueError, match='reconvert'):
        GV.check_axis_naming(dict(dataset='adt', video_id='x', provenance=dict(converter='old')))
