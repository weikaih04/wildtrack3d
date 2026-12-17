"""Exact 3D IoU against independent oracles; angles and WildDet3D-compatible error terms."""
import ast
from pathlib import Path

import numpy as np
import pytest
from scipy.optimize import linprog
from scipy.spatial import ConvexHull, HalfspaceIntersection
from scipy.spatial.transform import Rotation

from wilddet3d.wt3d import boxes as B
from wilddet3d.eval.track3d import geometry as G

ROOT = Path(__file__).resolve().parents[2]


def halfspaces(c, d, R):
    """Box as A x + b <= 0 (scipy HalfspaceIntersection convention)."""
    h = np.asarray(d, float)[::-1]/2
    rows = []
    for axis in range(3):
        for sign in (1., -1.):
            n = sign*R[:, axis]
            rows.append([*n, -(n @ c) - h[axis]])
    return np.array(rows)


def oracle_iou(c1, d1, R1, c2, d2, R2):
    hs = np.vstack([halfspaces(c1, d1, R1), halfspaces(c2, d2, R2)])
    A, b = hs[:, :3], hs[:, 3]
    norm = np.linalg.norm(A, axis=1)
    res = linprog([0, 0, 0, -1], A_ub=np.hstack([A, norm[:, None]]), b_ub=-b, bounds=[(None, None)]*3 + [(0, None)])
    v1, v2 = np.prod(d1), np.prod(d2)
    if not res.success or res.x[3] < 1e-7:
        return 0.
    inter = ConvexHull(HalfspaceIntersection(hs, res.x[:3]).intersections).volume
    return inter/(v1 + v2 - inter)


def yaw_oracle_iou(c1, d1, yaw1, c2, d2, yaw2):
    """Boxes rotated only about the camera y axis: exact footprint (x, z) area x y-overlap."""
    shapely = pytest.importorskip('shapely.geometry')

    def footprint(c, d, yaw):
        corners = B.corners(c, d, Rotation.from_euler('y', yaw).as_matrix())
        return shapely.MultiPoint([(p[0], p[2]) for p in corners]).convex_hull

    inter_area = footprint(c1, d1, yaw1).intersection(footprint(c2, d2, yaw2)).area
    y_overlap = max(0., min(c1[1]+d1[1]/2, c2[1]+d2[1]/2) - max(c1[1]-d1[1]/2, c2[1]-d2[1]/2))
    inter = inter_area*y_overlap
    return inter/(np.prod(d1) + np.prod(d2) - inter)


def test_identical_disjoint_contained():
    R = Rotation.random(3, random_state=0).as_matrix()
    c = np.array([[0, 0, 5], [1, 2, 9], [-3, 1, 4]], float)
    d = np.array([[1, 2, 3], [0.5, 0.5, 4], [2, 2, 2]], float)
    assert np.allclose(G.iou3d(c, d, R, c, d, R), 1, atol=1e-9)
    assert np.allclose(G.iou3d(c, d, R, c + 50, d, R), 0)
    inner = d*0.5
    assert np.allclose(G.iou3d(c, inner, R, c, d, R), 0.125, atol=1e-9)


def test_identical_boxes_with_float32_rotations():
    R = Rotation.random(200, random_state=12).as_matrix().astype(np.float32)
    c = np.random.default_rng(13).normal(size=(200, 3)).astype(np.float32) + [0, 0, 8]
    d = np.random.default_rng(14).uniform(.05, 4, (200, 3)).astype(np.float32)
    assert np.abs(G.iou3d(c, d, R, c, d, R) - 1).max() < 1e-6


def test_axis_aligned_closed_form():
    rng = np.random.default_rng(1)
    for _ in range(50):
        c1, c2 = rng.uniform(-1, 1, 3), rng.uniform(-1, 1, 3)
        d1, d2 = rng.uniform(.3, 2, 3), rng.uniform(.3, 2, 3)
        lo = np.maximum(c1 - d1[::-1]/2, c2 - d2[::-1]/2)
        hi = np.minimum(c1 + d1[::-1]/2, c2 + d2[::-1]/2)
        inter = np.prod(np.clip(hi - lo, 0, None))
        expected = inter/(np.prod(d1) + np.prod(d2) - inter)
        got = G.iou3d(c1[None], d1[None], np.eye(3)[None], c2[None], d2[None], np.eye(3)[None])[0]
        assert got == pytest.approx(expected, abs=1e-9)


def test_symmetric_relabelling_is_the_same_box():
    # A box rotated 90 deg about its H axis with W and L swapped is the identical solid.
    c, d = np.array([0., 0, 6]), np.array([1., 2, 3])
    R = Rotation.from_euler('y', 0.3).as_matrix()
    R90 = R @ Rotation.from_euler('y', np.pi/2).as_matrix()
    assert np.abs(B.corners(c, d, R) - B.corners(c, d[[2, 1, 0]], R90)).min(0).max() < 10  # sanity
    iou = G.iou3d(c[None], d[None], R[None], c[None], d[[2, 1, 0]][None], R90[None])[0]
    assert iou == pytest.approx(1., abs=1e-9)


def test_yaw_only_against_shapely_oracle():
    rng = np.random.default_rng(2)
    n = 300
    c1 = rng.uniform(-1, 1, (n, 3)) + [0, 0, 8]
    c2 = c1 + rng.normal(0, 0.6, (n, 3))
    d1, d2 = rng.uniform(.3, 3, (n, 3)), rng.uniform(.3, 3, (n, 3))
    y1, y2 = rng.uniform(-np.pi, np.pi, n), rng.uniform(-np.pi, np.pi, n)
    R1 = Rotation.from_euler('y', y1[:, None]).as_matrix()
    R2 = Rotation.from_euler('y', y2[:, None]).as_matrix()
    got = G.iou3d(c1, d1, R1, c2, d2, R2)
    expected = np.array([yaw_oracle_iou(c1[i], d1[i], y1[i], c2[i], d2[i], y2[i]) for i in range(n)])
    assert np.abs(got - expected).max() < 1e-7
    assert (expected > 0.05).sum() > 100  # the test exercises real overlaps


def test_general_rotations_against_halfspace_oracle():
    rng = np.random.default_rng(3)
    n = 300
    c1 = rng.uniform(-1, 1, (n, 3))
    c2 = c1 + rng.normal(0, 0.5, (n, 3))
    d1, d2 = rng.uniform(.3, 3, (n, 3)), rng.uniform(.3, 3, (n, 3))
    R1, R2 = Rotation.random(n, random_state=4).as_matrix(), Rotation.random(n, random_state=5).as_matrix()
    got = G.iou3d(c1, d1, R1, c2, d2, R2)
    expected = np.array([oracle_iou(c1[i], d1[i], R1[i], c2[i], d2[i], R2[i]) for i in range(n)])
    assert np.abs(got - expected).max() < 1e-7
    assert (expected > 0.05).sum() > 100


def test_monte_carlo_sanity():
    rng = np.random.default_rng(6)
    c1, d1, R1 = np.array([0., 0, 0]), np.array([1., 2, 1.5]), Rotation.from_rotvec([0.3, 0.8, -0.2]).as_matrix()
    c2, d2, R2 = np.array([0.3, 0.2, 0.1]), np.array([1.2, 1., 2.]), Rotation.from_rotvec([-0.5, 0.1, 0.4]).as_matrix()
    pts = rng.uniform(-2.5, 2.5, (400000, 3))
    inside = lambda c, d, R: np.all(np.abs((pts - c) @ R) <= np.asarray(d)[::-1]/2, 1)
    a, b = inside(c1, d1, R1), inside(c2, d2, R2)
    mc = (a & b).sum()/(a | b).sum()
    assert G.iou3d(c1[None], d1[None], R1[None], c2[None], d2[None], R2[None])[0] == pytest.approx(mc, abs=0.004)


def test_geodesic_and_symmetric_angles():
    R = Rotation.random(20, random_state=7).as_matrix()
    for deg in (0., 0.01, 1., 37., 179.9):
        R2 = R @ Rotation.from_euler('x', deg, degrees=True).as_matrix()
        assert np.allclose(G.geodesic_deg(R, R2), deg, atol=1e-6)
    # Flipping a box 180 deg about any local axis is a box symmetry.
    flip = R @ Rotation.from_euler('z', 180, degrees=True).as_matrix()
    assert np.allclose(G.min_angle_deg(flip, R, G.BOX_GROUP), 0, atol=1e-6)
    d = np.tile([1., 2., 3.], (20, 1))
    assert np.allclose(G.symmetric_aoe_deg(flip, d, R, d), 0, atol=1e-6)
    # Relabelled axes (W and L swapped, rotated 90 deg about H) are the same solid.
    R90 = R @ Rotation.from_euler('y', 90, degrees=True).as_matrix()
    assert np.allclose(G.symmetric_aoe_deg(R90, d[:, [2, 1, 0]], R, d), 0, atol=1e-6)
    # ... but with unchanged extents the relabelling is a real 90 degree error.
    assert np.allclose(G.symmetric_aoe_deg(R90, d, R, d), 90, atol=1e-6)
    assert len(G.CUBE_GROUP) == 24 and np.allclose(np.linalg.det(G.CUBE_GROUP), 1)


def _load_reference_canonicalize():
    source = (ROOT/'wilddet3d/eval/detect3d.py').read_text()
    tree = ast.parse(source)
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == '_canonicalize_rotation_np')
    namespace = {'np': np}
    exec(compile(ast.Module(body=[node], type_ignores=[]), 'detect3d.py', 'exec'), namespace)
    return namespace['_canonicalize_rotation_np']


def test_wilddet3d_canonical_is_identical_to_detect3d():
    reference = _load_reference_canonicalize()
    rng = np.random.default_rng(8)
    for R in Rotation.random(200, random_state=9).as_matrix():
        dims = rng.uniform(.2, 3, 3)
        assert np.array_equal(G.wilddet3d_canonical(R, dims), reference(R, dims))


def test_wilddet3d_aoe_matches_its_torch_implementation():
    torch = pytest.importorskip('torch')
    from wilddet3d.ops.rotation import so3_relative_angle
    R1, R2 = Rotation.random(64, random_state=10).as_matrix(), Rotation.random(64, random_state=11).as_matrix()
    R2[:8] = R1[:8] @ Rotation.from_euler('y', np.linspace(0, 6, 8)[:, None], degrees=True).as_matrix()
    R2[8:12] = R1[8:12] @ Rotation.from_euler('y', np.linspace(176, 180, 4)[:, None], degrees=True).as_matrix()
    ref = so3_relative_angle(torch.tensor(R1), torch.tensor(R2), cos_bound=1e-2, eps=1e-3).numpy()
    assert np.allclose(G.wilddet3d_aoe_deg(R1, R2), np.degrees(ref), atol=1e-8)
    assert G.wilddet3d_aoe_deg(np.eye(3), np.eye(3)) == pytest.approx(4.048, abs=1e-3)  # documented quirk


def test_scale_errors_and_iou2d_and_ray():
    assert G.wilddet3d_scale_error([1, 2, 3], [1, 2, 3]) == pytest.approx(0)
    assert G.wilddet3d_scale_error([2, 2, 2], [1, 1, 1]) == pytest.approx(1 - 1/8)
    assert G.wilddet3d_scale_error([3, 2, 1], [1, 2, 3]) > 0.3
    assert G.canonical_scale_error([3, 2, 1], [1, 2, 3]) == pytest.approx(0)
    assert G.iou2d([[0, 0, 2, 2]], [[1, 1, 3, 3]])[0] == pytest.approx(1/7)
    assert G.iou2d([[0, 0, 2, 2]], [[-1, -1, -1, -1]])[0] == 0
    along, lateral = G.ray_decomposition([[0, 0, 11], [1, 0, 10]], [[0, 0, 10], [0, 0, 10]])
    assert np.allclose(along, [1, 0]) and np.allclose(lateral, [0, 1])
