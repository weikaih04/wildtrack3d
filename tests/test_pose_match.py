"""PoseMatchHead geometry (CPU): GT correspondences, RANSAC-Umeyama, pose recovery from perfect matches."""
import math

import torch
import torch.nn.functional as F

from wilddet3d.unified.pose_match import (PoseMatchHead, cell_centers, cell_depth, cell_masks_from, gt_correspondence,
                                          match_loss, ransac_umeyama, relative_pose, solve_relative_pose, umeyama)

HW, G = (1008, 1008), 72


def rot(axis, deg):
    a = torch.tensor(axis, dtype=torch.float64)
    a = a / a.norm()
    th = math.radians(deg)
    Kx = torch.tensor([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]], dtype=torch.float64)
    return (torch.eye(3, dtype=torch.float64) + math.sin(th) * Kx + (1 - math.cos(th)) * Kx @ Kx).float()


def K():
    return torch.tensor([[900., 0, 504], [0, 900., 504], [0, 0, 1]])


def render_sphere(R, t, radius=0.12, H=1008, W=1008):
    """Depth [1,H,W] and mask of a sphere (object at pose R, t; centre = t). Sphere geometry is pose-
    independent but correspondences are not: the test only needs a closed surface with exact depth."""
    k = K()
    v, u = torch.meshgrid(torch.arange(H) + .5, torch.arange(W) + .5, indexing='ij')
    d = torch.stack([(u - k[0, 2]) / k[0, 0], (v - k[1, 2]) / k[1, 1], torch.ones_like(u)], -1)
    d = d / d.norm(dim=-1, keepdim=True)
    b = (d * t).sum(-1)
    disc = b ** 2 - (t.norm() ** 2 - radius ** 2)
    hit = disc > 0
    s = b - disc.clamp_min(0).sqrt()
    z = torch.where(hit, s * d[..., 2], torch.zeros_like(s))
    return z[None], hit


def scene():
    Ra, ta = rot([0, 1, 0], 10), torch.tensor([0.02, -0.01, 0.6])
    Rt, tt = rot([1, 1, 0], 35) @ Ra, torch.tensor([-0.03, 0.02, 0.55])
    za, ma = render_sphere(Ra, ta)
    zt, mt = render_sphere(Rt, tt)
    depth = torch.stack([za, zt])                  # [2,1,H,W]
    masks = torch.stack([ma, mt])
    Ks = K()[None].repeat(2, 1, 1)
    return (Ra, ta), (Rt, tt), depth, masks, Ks


def test_umeyama_and_ransac_recover_a_rigid_transform():
    torch.manual_seed(0)
    R, t = rot([0.3, 1, 0.2], 50), torch.tensor([0.1, -0.2, 0.3])
    src = torch.randn(200, 3) * 0.1
    dst = src @ R.T + t
    R2, t2 = umeyama(src.double(), dst.double())
    torch.testing.assert_close(R2.float(), R, atol=1e-5, rtol=0)
    dst_noisy = dst.clone()
    dst_noisy[:80] += torch.randn(80, 3) * 0.3                  # 40 % outliers
    R3, t3, inl = ransac_umeyama(src, dst_noisy, thresh=0.01, generator=torch.Generator().manual_seed(0))
    torch.testing.assert_close(R3, R, atol=1e-4, rtol=0)
    torch.testing.assert_close(t3, t, atol=1e-4, rtol=0)
    assert int(inl[80:].sum()) == 120 and int(inl[:80].sum()) < 5


def perfect_output(depth, masks, Ks, R_rel, t_rel):
    """A PoseMatchHead-shaped output whose descriptors match exactly the GT correspondences."""
    cells = cell_masks_from(masks.float(), G, 0.99)
    head = PoseMatchHead(in_dim=8, dim=16, desc_dim=8, max_tokens=10 ** 6).eval()
    out = dict(indices=head.select(cells), dustbin=torch.tensor(-1e4), temperature=torch.tensor(0.01), num_frames=2)
    out['desc'] = [None, None]
    tgt = gt_correspondence(out, 1, depth, masks, Ks, R_rel, t_rel, HW, G)
    na, nt = len(out['indices'][0]), len(out['indices'][1])
    da = F.normalize(torch.randn(na, 64), dim=-1)
    dt = F.normalize(torch.randn(nt, 64), dim=-1)
    real = (tgt >= 0) & (tgt < na)
    dt[real] = da[tgt[real]]
    out['desc'] = [da, dt]
    return out, tgt


def test_gt_correspondence_and_pose_from_perfect_matches():
    (Ra, ta), (Rt, tt), depth, masks, Ks = scene()
    R_rel, t_rel = relative_pose(Ra, ta, Rt, tt)
    out, tgt = perfect_output(depth, masks, Ks, R_rel, t_rel)
    na = len(out['indices'][0])
    assert int(((tgt >= 0) & (tgt < na)).sum()) > 200                 # most of the visible cap matches
    assert int((tgt == na).sum()) > 0                                  # some cells are occluded in the anchor
    res = solve_relative_pose(out, 1, depth, Ks, HW, G, thresh=0.02, generator=torch.Generator().manual_seed(0))
    assert res is not None and res['inliers'] > 100
    # exact up to cell quantisation: the anchor point is its cell centre (14 px ~ 9 mm here), which limits a
    # 12 cm sphere to ~1.5 deg; the translation error is that rotation error times the 0.55 m distance
    angle = torch.rad2deg(torch.arccos(((res['R'] @ R_rel.T).trace() - 1).clamp(-2, 2) / 2))
    assert float(angle) < 2.5 and float((res['t'] - t_rel).norm()) < 0.02


def test_head_forward_loss_and_gradients():
    torch.manual_seed(0)
    (Ra, ta), (Rt, tt), depth, masks, Ks = scene()
    R_rel, t_rel = relative_pose(Ra, ta, Rt, tt)
    head = PoseMatchHead(in_dim=32, dim=32, desc_dim=16, layers=1, heads=4, max_tokens=256).train()
    tokens = torch.randn(2, G * G, 32, requires_grad=True)
    out = head(tokens, cell_masks_from(masks.float(), G), generator=torch.Generator().manual_seed(0))
    assert [len(i) for i in out['indices']] == [256, 256] and out['desc'][1].shape == (256, 16)
    tgt = gt_correspondence(out, 1, depth, masks, Ks, R_rel, t_rel, HW, G)
    loss, stats = match_loss(out, {1: tgt})
    loss.backward()
    assert torch.isfinite(loss) and stats['match_cells'] > 0
    assert tokens.grad.abs().sum() > 0 and head.dustbin.grad is not None
    # no object cells anywhere: a zero loss that still touches the parameters
    empty = head(tokens.detach(), torch.zeros(2, G, G, dtype=torch.bool))
    loss0, _ = match_loss(empty, {1: torch.zeros(0, dtype=torch.long)})
    assert float(loss0) == 0


def test_cell_depth_is_the_object_mean():
    depth = torch.full((1, 1, 144, 144), 2.0)
    mask = torch.zeros(1, 144, 144, dtype=torch.bool)
    mask[:, :2, :2] = True                                           # one quarter of cell (0, 0)
    depth[:, :, :2, :2] = 1.0
    z = cell_depth(depth, mask, 72)
    assert float(z[0, 0]) == 1.0 and float(z[0, 1]) == 0.0
    c = cell_centers(72, (1008, 1008), 'cpu')
    assert c[0].tolist() == [7.0, 7.0] and c[73].tolist() == [21.0, 21.0]


def test_icp_refines_a_quantised_pose_on_a_nonsymmetric_shape():
    from wilddet3d.unified.pose_match import icp_refine
    torch.manual_seed(0)
    # an L-shaped cloud (no rotational symmetry), seen partially from two poses
    pts = torch.cat([torch.rand(3000, 3) * torch.tensor([0.12, 0.02, 0.02]),
                     torch.rand(3000, 3) * torch.tensor([0.02, 0.08, 0.02]),
                     torch.rand(1500, 3) * torch.tensor([0.02, 0.02, 0.05])])
    R_rel, t_rel = rot([0.2, 1, 0.1], 25), torch.tensor([0.03, -0.02, 0.05])
    src = pts[:6000]
    dst = (pts[1500:] @ R_rel.T + t_rel)
    R0 = rot([1, 0, 0], 2.0) @ R_rel
    R, t, frac = icp_refine(src, dst, R0, t_rel + 0.005, max_dist=0.02)
    angle = torch.rad2deg(torch.arccos(((R @ R_rel.T).trace() - 1).clamp(-2, 2) / 2))
    assert float(angle) < 0.5 and float((t - t_rel).norm()) < 0.003 and frac > 0.6


def test_clip_pose_loss_on_a_two_frame_clip():
    from wilddet3d.unified.pose_match import clip_pose_loss
    (Ra, ta), (Rt, tt), depth, masks, Ks = scene()

    def quat(Rm):
        import numpy as np
        from scipy.spatial.transform import Rotation
        x, y, z, w = Rotation.from_matrix(Rm.double().numpy()).as_quat()
        return torch.tensor([w, x, y, z], dtype=torch.float32)
    boxes = torch.stack([torch.cat([ta, torch.ones(3) * 0.24, quat(Ra)]), torch.cat([tt, torch.ones(3) * 0.24, quat(Rt)])])
    pt = dict(masks=masks[:, None], mask_valid=torch.ones(2, 1, dtype=torch.bool), boxes3d=boxes[:, None],
              valid=torch.ones(2, 1, dtype=torch.bool))
    head = PoseMatchHead(in_dim=16, dim=16, desc_dim=8, layers=1, heads=2, max_tokens=128).train()
    tokens = torch.randn(2, G * G, 16, requires_grad=True)
    loss, stats = clip_pose_loss(head, tokens, pt, depth, Ks, HW, generator=torch.Generator().manual_seed(0))
    loss.backward()
    assert stats['pose_objects'] == 1 and stats['match_cells'] > 50 and torch.isfinite(loss) and float(loss) > 0
    # an object invisible on the anchor frame contributes nothing (but the loss still reaches the head)
    pt['mask_valid'][0] = False
    loss0, stats0 = clip_pose_loss(head, tokens.detach(), pt, depth, Ks, HW)
    assert stats0['pose_objects'] == 0 and float(loss0) == 0
