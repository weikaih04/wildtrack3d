import sys
from copy import deepcopy

import pytest
import torch

from wilddet3d.depth.optional_depth import OptionalDepthFusion, patch_depth, patch_rays


def test_import_does_not_load_lingbot():
    # a fresh interpreter: in a full test run other test modules have already imported the LingBot backend
    import subprocess
    code = ("import sys; import wilddet3d.depth.optional_depth; "
            "assert 'mdm.model.v2' not in sys.modules and 'wilddet3d.depth.lingbot_backend' not in sys.modules")
    subprocess.run([sys.executable, '-c', code], check=True)


def test_sparse_mean_missing_padding_and_targets_unchanged():
    f = torch.zeros(1, 4, 2, 2)
    d = torch.tensor([[[[2., 4., 0., float('nan')], [0., 0., 0., 0.],
                        [8., 8., 7., 7.], [8., 8., 7., 7.]]]])
    before = d.clone()
    mean, coverage = patch_depth(d, None, f, (4, 4))
    torch.testing.assert_close(mean, torch.tensor([[[[3., -1.], [8., 7.]]]]))
    assert coverage[0, 0, 0, 0] == .5
    padded, _ = patch_depth(d, None, f, (4, 4), [[0, 0, 0, 2]])
    assert (padded[:, :, 1] == -1).all()
    torch.testing.assert_close(d, before, equal_nan=True)
    with pytest.raises(ValueError, match='align'):
        patch_depth(d, None, f, (8, 8))


@pytest.mark.parametrize('depth_present', [False, True])
def test_identity_initialization_and_depth_gradients(depth_present):
    torch.manual_seed(2)
    f = torch.randn(2, 8, 3, 4)
    k = torch.tensor([[20., 0., 8.], [0., 20., 6.], [0., 0., 1.]]).repeat(2, 1, 1)
    d = torch.full((2, 1, 12, 16), 5.) if depth_present else None
    module = OptionalDepthFusion(8).eval()
    out = module([f], d, intrinsics=k, image_hw=(12, 16))[0]
    torch.testing.assert_close(out, f, rtol=0, atol=0)
    out.sum().backward()
    assert (module.depth_proj.weight.grad.abs().sum() > 0) == depth_present
    assert torch.isfinite(module.depth_proj.weight.grad).all()


def test_rays_use_intrinsics_and_pixel_centers():
    f = torch.zeros(1, 4, 1, 1)
    k = torch.tensor([[[10., 0., 4.], [0., 10., 3.], [0., 0., 1.]]])
    torch.testing.assert_close(patch_rays(k, f, (6, 8)).flatten(), torch.tensor([0., 0., 1.]))
    with pytest.raises(ValueError, match='intrinsics'):
        patch_rays(None, f, (6, 8))


def test_dropout_and_mask_are_effective_after_learning():
    m = OptionalDepthFusion(4, with_rays=False, depth_dropout=1.)
    with torch.no_grad():
        m.depth_proj.weight.fill_(1)
    f = torch.zeros(1, 4, 2, 2)
    d = torch.full((1, 1, 4, 4), 3.)
    assert (m([f], d, image_hw=(4, 4))[0] == 0).all()
    m.eval()
    torch.testing.assert_close(m([f], d, image_hw=(4, 4))[0], torch.full_like(f, torch.log1p(torch.tensor(3.))))
    assert (m([f], d, torch.zeros_like(d, dtype=torch.bool), image_hw=(4, 4))[0] == 0).all()


@pytest.mark.parametrize('shape', [(28, 42, 2, 3), (1008, 1008, 72, 72)])
def test_patch_means_match_explicit_nonoverlapping_reference(shape):
    h, w, fh, fw = shape
    torch.manual_seed(4)
    depth = torch.rand(1, 1, h, w)*100
    depth[torch.rand_like(depth) < .7] = 0
    reference = depth.reshape(1, 1, fh, h//fh, fw, w//fw).permute(0, 1, 2, 4, 3, 5)
    count = (reference > 0).sum((-1, -2))
    expected = torch.where(count > 0, reference.sum((-1, -2))/count.clamp_min(1), -1)
    actual, _ = patch_depth(depth, None, torch.zeros(1, 2, fh, fw), (h, w))
    torch.testing.assert_close(actual, expected)


def test_explicit_depth_stays_fp32_and_is_not_overwritten_by_fusion():
    module = OptionalDepthFusion(8, depth_dropout=0).eval()
    features = torch.randn(1, 8, 2, 2)
    depth = torch.full((1, 1, 28, 28), 12.34567)
    patch, _ = module.prepare(features.bfloat16(), depth, image_hw=(28, 28))
    assert patch.dtype == torch.float32
    original = patch.clone()
    with torch.autocast('cpu', dtype=torch.bfloat16):
        module.fuse_patch(features, patch, image_hw=(28, 28))
    torch.testing.assert_close(patch, original, atol=0, rtol=0)
    assert not torch.equal(patch, patch.bfloat16().float())


def test_missing_nan_inf_negative_and_validity():
    f = torch.zeros(1, 2, 2, 2)
    d = torch.tensor([[[float('nan'), float('inf')], [-4., 0.]]])
    patch, coverage = patch_depth(d, None, f, (2, 2))
    assert (patch == -1).all() and (coverage == 0).all()
    with pytest.raises(ValueError, match='requires'):
        patch_depth(None, torch.ones_like(d), f, (2, 2))
    with pytest.raises(ValueError, match='shape'):
        patch_depth(d, torch.ones(1, 3, 3), f, (2, 2))


def test_one_dropout_decision_for_all_fpn_levels():
    module = OptionalDepthFusion(2, depth_dropout=.5).train()
    with torch.no_grad():
        module.depth_proj.weight.fill_(1)
    torch.manual_seed(21)
    f = [torch.zeros(16, 2, 4, 4), torch.zeros(16, 2, 2, 2)]
    out = module(f, torch.ones(16, 1, 28, 28)*7, image_hw=(28, 28))
    torch.testing.assert_close(out[0][:, :, 0, 0], out[1][:, :, 0, 0])
    assert (out[0] == 0).any() and (out[0] > 0).any()


@pytest.mark.parametrize('channels', [4, 16])
def test_independent_depth_projection_matches_literal_concat(channels):
    from wilddet3d.tracking.depth_memory import DepthLinear
    source = torch.nn.Linear(channels, channels)
    layer = DepthLinear.from_linear(source)
    x = torch.randn(2, 13, channels)
    d = torch.randn(2, 13, 1)
    torch.testing.assert_close(layer(torch.cat((x, d), -1)), source(x), rtol=0, atol=0)
    with torch.no_grad():
        layer.depth_proj.weight.normal_()
    joined = torch.cat((x, d), -1).requires_grad_()
    actual = layer(joined)
    expected = torch.nn.functional.linear(joined, torch.cat((source.weight, layer.depth_proj.weight), 1), source.bias)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
    g1 = torch.autograd.grad(actual.square().sum(), joined, retain_graph=True)[0]
    g2 = torch.autograd.grad(expected.square().sum(), joined)[0]
    torch.testing.assert_close(g1, g2, rtol=1e-5, atol=2e-5)
