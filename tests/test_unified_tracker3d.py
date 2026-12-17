"""v5 tracker3d (UNIFIED_TRACKER3D): patch 3D points, zero-init identity, pointer residual (CPU)."""
import pytest
import torch

from wilddet3d.unified.tracker3d import PE_IN, PTR_IN, Tracker3D, box_features, parse_modes, patch_points, point_features


def test_parse_modes():
    assert parse_modes('off') == frozenset()
    assert parse_modes('pe,ptr') == {'pe', 'ptr'}
    with pytest.raises(ValueError):
        parse_modes('memory')


def test_patch_points_backproject_plane():
    H = W = 56
    K = torch.tensor([[50., 0, 28], [0, 50., 28], [0, 0, 1]])
    depth = torch.full((1, H, W), 2.0)
    depth[:, :, :14] = 0                                   # left quarter: no depth
    xyz, valid = patch_points(depth, K, (4, 4), (H, W))
    assert xyz.shape == (16, 3) and valid.shape == (16,)
    grid = valid.reshape(4, 4)
    assert not grid[:, 0].any() and grid[:, 1:].all()
    p = xyz.reshape(4, 4, 3)
    assert torch.allclose(p[..., 2][:, 1:], torch.tensor(2.0))
    u = (torch.arange(4) + 0.5) * W / 4                    # patch centres
    assert torch.allclose(p[0, 1:, 0], (u[1:] - 28) / 50 * 2)
    f = point_features(xyz, valid)
    assert f.shape == (16, PE_IN) and (f[~valid] == 0).all() and (f[valid][:, -1] == 1).all()


def test_point_encoding_starts_as_identity_and_trains():
    torch.manual_seed(0)
    t3d = Tracker3D('pe,ptr', dim=8, hidden=16)
    feats = [torch.randn(64, 1, 8), torch.randn(16, 1, 8, requires_grad=True)]
    features = {'sam2_backbone_out': dict(vision_feats=feats, feat_sizes=[(8, 8), (4, 4)]), 'interactive': None}
    depth = torch.rand(1, 32, 32) + 1
    K = torch.tensor([[30., 0, 16], [0, 30., 16], [0, 0, 1]])
    out = t3d.add_point_encoding(features, depth, K, (32, 32))
    top = out['sam2_backbone_out']['vision_feats'][-1]
    assert torch.equal(top, feats[-1])                     # zero-init: unchanged tracker
    assert features['sam2_backbone_out']['vision_feats'][-1] is feats[-1]   # input not modified
    (top ** 2).sum().backward()
    assert t3d.pe[-1].weight.grad.abs().sum() > 0          # the zero layer gets a gradient


def test_pointer_residual_zero_init_and_presence():
    torch.manual_seed(0)
    t3d = Tracker3D('ptr', dim=8, hidden=16)
    boxes = torch.tensor([[0.1, 0.2, 3.0, 0.5, 0.4, 0.3, 1, 0, 0, 0], [1, 0, 10, 2, 2, 2, 0.7, 0.7, 0, 0]])
    f = box_features(boxes, torch.tensor([0.9, 0.2]), torch.tensor([1.0, 0.0]))
    assert f.shape == (2, PTR_IN) and torch.isfinite(f).all()
    assert (t3d.pointer_residual(boxes, torch.ones(2), torch.ones(2)) == 0).all()
    torch.nn.init.normal_(t3d.ptr[-1].weight)
    r = t3d.pointer_residual(boxes, torch.ones(2), torch.tensor([1.0, 0.0]))
    assert r[0].abs().sum() > 0 and (r[1] == 0).all()     # absent objects keep their native pointer
