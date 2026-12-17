"""Decoupled metric scale of the 3D lift (UnifiedLift3D(scale_head=True)), on CPU without checkpoints."""
import math

import pytest
import torch

from wilddet3d.unified.lift3d import UnifiedLift3D, normalize_depth

DIM, TOK, SIDE, PATCH = 64, 16, 6, 14
HW = (SIDE * PATCH, SIDE * PATCH)
K = torch.tensor([[50., 0, 40], [0, 50., 42], [0, 0, 1]])
BOXES = torch.tensor([[10., 12., 40., 50.], [30., 20., 80., 70.], [5., 5., 20., 25.]])


def make(scale_head, seed=0, randomise_scale_mlp=False):
    torch.manual_seed(seed)
    lift = UnifiedLift3D(feat_dim=8, token_dim=TOK, dim=DIM, in_depth=1, cross_depth=2, scale_head=scale_head,
                         depth_tokens=True, depth_query=True).eval()
    with torch.no_grad():   # the depth MLPs start at zero; make them matter for the invariance tests
        for mlp in (lift.depth2emb, lift.boxdepth2emb) + ((lift.scale_mlp,) if randomise_scale_mlp else ()):
            for p in mlp.parameters():
                p.normal_(0, 0.2)
    return lift


def inputs(seed=1, B=2):
    g = torch.Generator().manual_seed(seed)
    trunk = torch.randn(B, 8, SIDE, SIDE, generator=g)
    depth = torch.rand(B, 1, SIDE, SIDE, generator=g) * 4 + 1
    depth[:, :, 0, :2] = -1                     # some missing patches
    tokens = torch.randn(len(BOXES), TOK, generator=g)
    return trunk, depth, tokens


def run(lift, trunk, depth, tokens, image_index=torch.tensor([0, 1, 1])):
    enc = lift.encode(trunk, depth, K[None].expand(len(trunk), 3, 3), HW)
    reg, quality, relative = lift.lift(enc, image_index, BOXES, tokens, HW, 'tracker', return_relative=True)
    return enc, reg, quality, relative


def test_normalize_depth_divides_by_the_median_of_valid_patches():
    d = torch.tensor([[[[2., 4., -1.], [8., -1., 0.]]]])
    rel, m, has = normalize_depth(torch.cat([d, torch.full_like(d, -1.)]))
    assert has.tolist() == [1., 0.]
    assert m[0].item() == pytest.approx(math.log(4.))          # median of {2, 4, 8}
    assert m[1].item() == 0.
    assert torch.allclose(rel[0, 0], torch.tensor([[.5, 1., -1.], [2., -1., -1.]]))
    assert (rel[1] == -1).all()


def test_off_by_default_keeps_the_plain_lift():
    lift = make(False)
    assert lift.scale_mlp is None and not any(k.startswith('scale_mlp') for k in lift.state_dict())
    trunk, depth, tokens = inputs()
    enc, reg, _, relative = run(lift, trunk, depth, tokens)
    assert enc.log_scale is None and torch.equal(reg, relative)


def test_scale_starts_at_the_median_input_depth_and_is_added_to_log_depth_and_sizes():
    lift = make(True)
    trunk, depth, tokens = inputs()
    depth[1] = -1                               # image 1 has no input depth
    enc, reg, _, relative = run(lift, trunk, depth, tokens)
    _, m, _ = normalize_depth(depth)
    assert torch.allclose(enc.log_scale, torch.stack([m[0], torch.tensor(0.)]))
    c = lift.box_coder
    delta = reg - relative
    s = enc.log_scale[torch.tensor([0, 1, 1])]
    assert torch.allclose(delta[:, 2], c.depth_scale * s)
    assert torch.allclose(delta[:, 3:6], c.dim_scale * s[:, None].expand(-1, 3))
    assert torch.equal(delta[:, :2], torch.zeros_like(delta[:, :2])) and torch.equal(delta[:, 6:], torch.zeros_like(delta[:, 6:]))


@pytest.mark.parametrize('k', [0.25, 3.0])
def test_relative_branch_is_scale_free_and_metric_output_scales_with_the_input_depth(k):
    lift = make(True, randomise_scale_mlp=True)
    trunk, depth, tokens = inputs()
    enc1, reg1, q1, rel1 = run(lift, trunk, depth, tokens)
    enc2, reg2, q2, rel2 = run(lift, trunk, torch.where(depth > 0, depth * k, depth), tokens)
    # Relative regression, quality and patch encoding never see the absolute scale.
    assert torch.allclose(rel1, rel2, atol=1e-5) and torch.allclose(q1, q2, atol=1e-5)
    assert torch.allclose(enc1.tokens, enc2.tokens, atol=1e-5)
    # The scale moves by log k plus whatever the (randomised) MLP reads from log m; at its zero init the
    # metric boxes scale exactly by k.
    fresh = make(True)
    e1, r1, _, _ = run(fresh, trunk, depth, tokens)
    e2, r2, _, _ = run(fresh, trunk, torch.where(depth > 0, depth * k, depth), tokens)
    assert torch.allclose(e2.log_scale - e1.log_scale, torch.full((2,), math.log(k)), atol=1e-5)
    c = fresh.box_coder
    assert torch.allclose(torch.exp(r2[:, 2] / c.depth_scale), k * torch.exp(r1[:, 2] / c.depth_scale), rtol=1e-4)
    assert torch.allclose(torch.exp(r2[:, 3:6] / c.dim_scale), k * torch.exp(r1[:, 3:6] / c.dim_scale), rtol=1e-4)


def test_gradients_reach_both_the_relative_head_and_the_scale_head():
    lift = make(True)
    lift.train()
    trunk, depth, tokens = inputs()
    _, reg, _, _ = run(lift, trunk, depth, tokens)
    reg[:, 2].sum().backward()
    assert lift.scale_mlp[-1].weight.grad.abs().sum() > 0
    assert lift.head.reg_branches[0][-1].weight.grad.abs().sum() > 0


def test_empty_query_set_and_bare_tensor_encoding():
    lift = make(True)
    trunk, depth, tokens = inputs()
    enc = lift.encode(trunk, depth, K[None].expand(2, 3, 3), HW)
    reg, q, rel = lift.lift(enc, torch.zeros(0, dtype=torch.long), BOXES[:0], tokens[:0], HW, 'tracker',
                            return_relative=True)
    assert reg.shape == (0, lift.box_coder.reg_dims) and rel.shape == reg.shape and q.shape == (0, 1)
    with pytest.raises(ValueError, match='scale_head'):
        lift.lift(enc.tokens, torch.tensor([0]), BOXES[:1], tokens[:1], HW, 'tracker')


def test_dense_depth_prediction_is_metric():
    torch.manual_seed(0)
    lift = UnifiedLift3D(feat_dim=8, token_dim=TOK, dim=DIM, in_depth=1, cross_depth=2, scale_head=True,
                         dense_depth=True).eval()
    trunk, depth, _ = inputs()
    e1 = lift.encode(trunk, depth, K[None].expand(2, 3, 3), HW)
    e2 = lift.encode(trunk, torch.where(depth > 0, depth * 2, depth), K[None].expand(2, 3, 3), HW)
    assert torch.allclose(e2.log_depth - e1.log_depth, torch.full_like(e1.log_depth, math.log(2.)), atol=1e-5)
