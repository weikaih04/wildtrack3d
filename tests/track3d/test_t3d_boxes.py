"""WildDet3D box convention: corners, Vis4D form, projections and masks."""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from wilddet3d.wt3d import boxes as B

# First annotation of InTheWild_v3_train_human.json (WildDet3D release): center_cam,
# dimensions [W, H, L], R_cam and the stored bbox3D_cam corners.
ITW_CENTER = [1.22691025405409, -6.71284842120076, 18.97761173963124]
ITW_DIMS = [2.030150342178783, 1.2324746504758122, 2.037958954167356]
ITW_R = [[-0.007041573524475098, -0.015909701585769653, -0.9998486042022705],
         [-0.10720229148864746, 0.994123101234436, -0.015063643455505371],
         [0.99421226978302, 0.10707998275756836, -0.008705765008926392]]
ITW_CORNERS = [[2.2588112354278564, -7.200936317443848, 17.907379150390625],
               [2.2444608211517334, -7.419410228729248, 19.933544158935547],
               [2.2248525619506836, -6.194178581237793, 20.06551742553711],
               [2.2392029762268066, -5.975704669952393, 18.039352416992188],
               [0.22896796464920044, -7.231517791748047, 17.889705657958984],
               [0.21461749076843262, -7.449991703033447, 19.915870666503906],
               [0.1950092315673828, -6.224760055541992, 20.04784393310547],
               [0.20935964584350586, -6.006286144256592, 18.021678924560547]]


def random_rotations(n, seed=0):
    return Rotation.random(n, random_state=seed).as_matrix()


# InTheWild_v3_v3det_human.json annotation 62: L/W = 2.9, so the local-axis assignment matters
# (the annotation above has W ~= L and cannot tell x=W from x=L apart).
V3DET_CENTER = [-0.037111987957606146, 0.00745254473058074, 2.9031514988436227]
V3DET_DIMS = [0.49593754443440363, 2.1107509697993927, 1.4386862624955148]
V3DET_R = [[-0.9858156442642212, 0.1640242487192154, -0.03554796427488327],
           [0.1677643209695816, 0.9570410251617432, -0.23649024963378906],
           [-0.004769273102283478, -0.2390994429588318, -0.9709833860397339]]
V3DET_CORNERS = [[0.5077353715896606, -1.0646231174468994, 3.39969539642334],
                 [-0.9105440378189087, -0.8232628107070923, 3.392833948135376],
                 [-0.5643297433853149, 1.196812391281128, 2.8881545066833496],
                 [0.8539496660232544, 0.9554523229598999, 2.8950161933898926],
                 [0.4901057481765747, -1.1819074153900146, 2.9181485176086426],
                 [-0.9281736612319946, -0.9405472278594971, 2.9112868309020996],
                 [-0.5819593667984009, 1.0795280933380127, 2.4066076278686523],
                 [0.8363200426101685, 0.8381679058074951, 2.413469076156616]]


@pytest.mark.parametrize('center, dims, R, expected', [
    (ITW_CENTER, ITW_DIMS, ITW_R, ITW_CORNERS), (V3DET_CENTER, V3DET_DIMS, V3DET_R, V3DET_CORNERS)])
def test_corners_match_released_wilddet3d_annotations_in_order(center, dims, R, expected):
    assert np.abs(B.corners(center, dims, R) - np.array(expected)).max() < 2e-6


def test_local_axes_are_l_h_w_with_dimensions_ordered_w_h_l():
    W, H, L = 2., 4., 6.
    c = B.corners([0, 0, 10], [W, H, L], np.eye(3))
    assert np.allclose(c.max(0) - c.min(0), [L, H, W])
    assert np.allclose(c[[1, 2, 5, 6], 0], L/2)  # heading face (+x) drawn thicker by the visualizer
    assert np.allclose(c[4:, 2], 10 + W/2)


def test_corners_broadcast_over_leading_dims():
    rng = np.random.default_rng(1)
    center, dims, R = rng.normal(size=(4, 5, 3)), rng.uniform(.1, 3, (4, 5, 3)), random_rotations(20).reshape(4, 5, 3, 3)
    batched = B.corners(center, dims, R)
    for i in range(4):
        for j in range(5):
            assert np.allclose(batched[i, j], B.corners(center[i, j], dims[i, j], R[i, j]))


def coco3d_reference(center, dims, R):
    """The exact expression in wilddet3d/data/datasets/coco3d.py (COCO3DDataset)."""
    from pyquaternion import Quaternion
    x, y, z, w = Rotation.from_matrix(np.array(R)).as_quat()
    width, height, length = dims
    return np.array([*center, width, length, height, *Quaternion([w, x, y, z]).elements])


def test_to_vis4d_is_identical_to_coco3d_dataset():
    rng = np.random.default_rng(2)
    for R in random_rotations(50, 3):
        center, dims = rng.normal(size=3)*5, rng.uniform(.1, 5, 3)
        assert np.allclose(B.to_vis4d(center, dims, R), coco3d_reference(center, dims, R), atol=1e-12, rtol=0)


def test_vis4d_corners_are_the_same_solid():
    torch = pytest.importorskip('torch')
    box3d = pytest.importorskip('vis4d.op.box.box3d')
    from vis4d.data.const import AxisMode
    rng = np.random.default_rng(4)
    R = random_rotations(30, 5)
    center, dims = rng.normal(size=(30, 3))*4 + [0, 0, 10], rng.uniform(.2, 4, (30, 3))
    ours = B.corners(center, dims, R)
    vis = box3d.boxes3d_to_corners(torch.from_numpy(B.to_vis4d(center, dims, R)), AxisMode.OPENCV).numpy()
    for a, b in zip(ours, vis):
        distance = np.linalg.norm(a[:, None] - b[None], axis=-1)
        assert distance.min(1).max() < 1e-6 and sorted(distance.argmin(1)) == list(range(8))


def test_vis4d_round_trip_and_quaternion_sign():
    rng = np.random.default_rng(6)
    R = random_rotations(40, 7)
    center, dims = rng.normal(size=(40, 3)), rng.uniform(.1, 3, (40, 3))
    v = B.to_vis4d(center, dims, R)
    c2, d2, R2 = B.from_vis4d(v)
    assert np.allclose(c2, center) and np.allclose(d2, dims) and np.allclose(R2, R, atol=1e-9)
    flipped = v.copy()
    flipped[:, 6:] *= -1
    assert np.allclose(B.from_vis4d(flipped)[2], R, atol=1e-9)
    with pytest.raises(ValueError):
        B.from_vis4d(np.zeros((2, 10)))
    assert B.to_vis4d(np.zeros((0, 3)), np.zeros((0, 3)), np.zeros((0, 3, 3))).shape == (0, 10)


K = np.array([[500., 0, 320], [0, 500, 240], [0, 0, 1]])


def test_box2d_inside_image():
    proj, trunc, truncation = B.box2d_from_3d([0, 0, 10], [1, 1, 1], np.eye(3), K, 640, 480)
    uv = B.project(K, B.corners([0, 0, 10], [1, 1, 1], np.eye(3)))
    assert np.allclose(proj, [*uv.min(0), *uv.max(0)], atol=1e-4)
    assert np.allclose(trunc, proj) and truncation == pytest.approx(0)


def test_box2d_partially_outside_and_fully_outside():
    proj, trunc, truncation = B.box2d_from_3d([3.3, 0, 5], [1, 1, 1], np.eye(3), K, 640, 480)
    assert proj[2] > 640 and trunc[2] == 640 and 0 < truncation < 1
    assert truncation == pytest.approx(1 - (trunc[2]-trunc[0])/(proj[2]-proj[0]), abs=1e-5)
    proj, trunc, truncation = B.box2d_from_3d([30, 0, 5], [1, 1, 1], np.eye(3), K, 640, 480)
    assert B.box_present(proj) and not B.box_present(trunc) and truncation == pytest.approx(1)


def test_box2d_near_plane_clipping_and_behind_camera():
    # Straddles the near plane: only the part with z >= 0.1 is projected; still finite.
    proj, trunc, truncation = B.box2d_from_3d([0, 0, 0.3], [1, 1, 1], np.eye(3), K, 640, 480)
    assert np.isfinite(proj).all() and B.box_present(proj)
    assert proj[0] < -500 and proj[2] > 1100  # edges reach the near plane far outside the image
    assert np.allclose(trunc, [0, 0, 640, 480])
    proj, trunc, truncation = B.box2d_from_3d([0, 0, -5], [1, 1, 1], np.eye(3), K, 640, 480)
    assert not B.box_present(proj) and not B.box_present(trunc) and truncation == -1


def test_box2d_vectorised_equals_single():
    rng = np.random.default_rng(8)
    R = random_rotations(24, 9).reshape(4, 6, 3, 3)
    center = rng.normal(size=(4, 6, 3))*[3, 1, 3] + [0, 0, 4]
    dims = rng.uniform(.2, 3, (4, 6, 3))
    batched = B.box2d_from_3d(center, dims, R, K, 640, 480)
    for i in range(4):
        for j in range(6):
            single = B.box2d_from_3d(center[i, j], dims[i, j], R[i, j], K, 640, 480)
            for a, b in zip(batched, single):
                assert np.allclose(a[i, j], b)


def test_mask_box_is_half_open_pixel_edges():
    mask = np.zeros((10, 12), bool)
    mask[3, 5] = True
    assert B.mask_box(mask).tolist() == [5, 3, 6, 4]
    mask[7, 9] = True
    assert B.mask_box(mask).tolist() == [5, 3, 10, 8]
    assert B.mask_box(np.zeros((4, 4), bool)).tolist() == [-1, -1, -1, -1]


def test_rotation_is_proper():
    good = random_rotations(5, 10)
    assert B.rotation_is_proper(good).all()
    bad = np.stack([np.diag([1., 1, -1]), 2*np.eye(3), np.full((3, 3), np.nan), np.eye(3) + 0.01])
    assert not B.rotation_is_proper(bad).any()


def test_box2d_with_per_frame_intrinsics_broadcasts():
    rng = np.random.default_rng(11)
    F, N = 5, 3
    R = random_rotations(F*N, 12).reshape(F, N, 3, 3)
    center = rng.normal(size=(F, N, 3)) + [0, 0, 6]
    dims = rng.uniform(.3, 2, (F, N, 3))
    Ks = np.stack([K*np.array([[1 + .1*f, 1, 1], [1, 1 + .1*f, 1], [1, 1, 1]]) for f in range(F)])
    batched = B.box2d_from_3d(center, dims, R, Ks[:, None], 640, 480)
    for f in range(F):
        single = B.box2d_from_3d(center[f], dims[f], R[f], Ks[f], 640, 480)
        for a, b in zip(batched, single):
            assert np.allclose(a[f], b)


def test_box2d_from_3d_drops_slivers_that_round_to_zero_width_in_float32():
    """A box whose clipped part is thinner than float32 resolution at the image edge is not 'inside'."""
    K = np.array([[1000., 0, 500], [0, 1000., 500], [0, 0, 1]])
    W = H = 1000
    # right face lands 1e-6 px inside the left image border after projection
    x_right = (-500 + 1e-6)*10/1000
    center = np.array([[x_right - 0.5, 0., 10.]])
    proj, trunc, truncation = B.box2d_from_3d(center, np.array([[1., 1., 1.]]), np.eye(3)[None], K, W, H)
    t = trunc[0]
    assert (t == -1).all() or (t[2] > t[0] and t[3] > t[1])
