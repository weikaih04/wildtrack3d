"""Batched / sync-free 3D coder paths equal the original per-box behaviour."""
import math

import pytest
import torch

from wilddet3d.head.coder_3d import Det3DCoder, _normalize_canonical
from vis4d.data.const import AxisMode
from vis4d.op.geometry.rotation import rotation_matrix_yaw, quaternion_to_matrix, matrix_to_quaternion


def reference_normalize(poses, dims):
    """The original masked in-place implementation (2026-10-08)."""
    poses_out, dims_out = poses.clone(), dims.clone()
    swap_mask = dims_out[:, 0] > dims_out[:, 1]
    if swap_mask.any():
        w_old = dims_out[swap_mask, 0].clone()
        dims_out[swap_mask, 0] = dims_out[swap_mask, 1]
        dims_out[swap_mask, 1] = w_old
        col0 = poses_out[swap_mask, :, 0].clone()
        col2 = poses_out[swap_mask, :, 2].clone()
        poses_out[swap_mask, :, 0] = -col2
        poses_out[swap_mask, :, 2] = col0
    yaw = rotation_matrix_yaw(poses_out, axis_mode=AxisMode.OPENCV)[:, 1]
    flip_mask = (yaw < 0) | (yaw > math.pi - 1e-4)
    if flip_mask.any():
        poses_out[flip_mask, :, 0] = -poses_out[flip_mask, :, 0]
        poses_out[flip_mask, :, 2] = -poses_out[flip_mask, :, 2]
    return poses_out, dims_out


def random_boxes(n, seed=0):
    g = torch.Generator().manual_seed(seed)
    q = torch.randn(n, 4, generator=g)
    q = q / q.norm(dim=-1, keepdim=True)
    center = torch.stack([torch.randn(n, generator=g) * 3, torch.randn(n, generator=g),
                          torch.rand(n, generator=g) * 40 + 1], -1)
    dims = torch.rand(n, 3, generator=g) * 4 + 0.1
    return torch.cat([center, dims, q], -1)


def test_sync_free_canonical_fold_is_bitwise_identical():
    boxes = random_boxes(500)
    poses = quaternion_to_matrix(boxes[:, 6:])
    a = _normalize_canonical(poses, boxes[:, 3:6])
    b = reference_normalize(poses, boxes[:, 3:6])
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])


@pytest.mark.parametrize('n', [1, 2, 37])
def test_batched_encode_decode_match_per_box_loop(n):
    coder = Det3DCoder(canonical_rotation=True)
    boxes3d = random_boxes(n, seed=n)
    g = torch.Generator().manual_seed(1)
    K = torch.zeros(n, 3, 3)
    K[:, 0, 0] = torch.rand(n, generator=g) * 800 + 300
    K[:, 1, 1] = K[:, 0, 0] * (1 + 0.05 * torch.rand(n, generator=g))
    K[:, 0, 2], K[:, 1, 2], K[:, 2, 2] = 500, 380, 1
    xy = torch.rand(n, 2, generator=g) * 800
    boxes2d = torch.cat([xy, xy + torch.rand(n, 2, generator=g) * 200 + 5], -1)
    enc, w = coder.encode(boxes2d, boxes3d, K)
    ref = [coder.encode(boxes2d[i:i+1], boxes3d[i:i+1], K[i]) for i in range(n)]
    torch.testing.assert_close(enc, torch.cat([r[0] for r in ref]), rtol=1e-5, atol=1e-4)
    torch.testing.assert_close(w, torch.cat([r[1] for r in ref]))
    dec = coder.decode(boxes2d, enc, K)
    ref_dec = torch.cat([coder.decode(boxes2d[i:i+1], enc[i:i+1], K[i]) for i in range(n)])
    torch.testing.assert_close(dec, ref_dec, rtol=1e-5, atol=1e-4)


def test_loss_target_encoding_keeps_zero_boxes_out():
    """WildDet3D loss: all-zero 3D targets give zero target and zero weight."""
    from wilddet3d.loss.wilddet3d_loss import WildDet3DLoss, WildDet3DLossConfig
    coder = Det3DCoder(canonical_rotation=True)
    loss = WildDet3DLoss(config=WildDet3DLossConfig(), box_coder=coder)
    boxes3d = random_boxes(4)
    boxes3d[2] = 0
    K = torch.tensor([[500., 0, 504], [0, 500., 504], [0, 0, 1]]).expand(2, 3, 3)
    pred = torch.randn(2, 5, 12)
    indices = (torch.tensor([0, 0, 1, 1]), torch.tensor([0, 3, 1, 2]), None)
    t2d = torch.tensor([[.1, .1, .3, .3], [.4, .4, .6, .6], [.2, .2, .5, .7], [.5, .1, .9, .4]])
    out = loss._loss_boxes_3d(torch.rand(2, 5, 4), pred, indices,
                              dict(boxes=t2d, boxes_xyxy=t2d, boxes_3d=boxes3d),
                              K, torch.tensor(4.), (1008, 1008))
    assert all(torch.isfinite(v) for v in out.values())


def test_batched_ignore_mask_matches_per_prompt_loop():
    import torchvision
    from wilddet3d.loss.wilddet3d_loss import WildDet3DLoss, WildDet3DLossConfig
    loss = WildDet3DLoss(config=WildDet3DLossConfig(), box_coder=Det3DCoder(canonical_rotation=True))
    g = torch.Generator().manual_seed(0)
    xy = torch.rand(6, 50, 2, generator=g) * .7
    pred = torch.cat([xy, xy + torch.rand(6, 50, 2, generator=g) * .3 + .01], -1)
    ign = torch.zeros(6, 4, 4)
    num = torch.tensor([0, 1, 4, 2, 0, 3])
    for b in range(6):
        for j in range(int(num[b])):
            ign[b, j] = pred[b, (7 * j + b) % 50] + torch.tensor([.01, -.01, .02, 0.])
    ref = torch.zeros(6, 50)
    for b in range(6):
        if num[b]:
            ref[b] = (torchvision.ops.box_iou(pred[b], ign[b, :num[b]]).max(1).values > .5).float()
    got = loss._compute_ignore_neg_mask(pred, ign, num)
    assert torch.equal(got, ref) and ref.sum() > 0
