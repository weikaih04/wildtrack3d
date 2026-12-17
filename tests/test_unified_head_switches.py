"""Unified-head switches of UnifiedLift3D (depth anchor, source pool / drop, box attention bias) on CPU."""
import math

import pytest
import torch

from wilddet3d.unified.lift3d import UnifiedLift3D, box_cell_mask, box_log_anchor

NEW_KEYS = ('depth_residual.', 'pool2emb.', 'box_bias_scale')


def make(**kw):
    torch.manual_seed(0)
    return UnifiedLift3D(feat_dim=8, token_dim=16, dim=64, in_depth=1, cross_depth=2, **kw).eval()


def inputs(B=2, side=6):
    torch.manual_seed(1)
    trunk = torch.randn(B, 8, side, side)
    depth = torch.rand(B, 1, side, side) * 5 + 1
    depth[0, 0, :2] = -1
    K = torch.tensor([[50., 0, 40], [0, 50., 42], [0, 0, 1]]).expand(B, 3, 3).clone()
    return trunk, depth, K, (side * 14, side * 14)


def objects():
    torch.manual_seed(2)
    index = torch.tensor([0, 1, 1, 0, 1])
    boxes = torch.tensor([[1., 2, 30, 40], [3, 3, 50, 50], [40, 10, 80, 60], [0, 0, 84, 84], [20, 20, 21, 21]])
    return index, boxes, torch.randn(5, 16)


def run(lift, depth=None, source='detector'):
    trunk, d, K, hw = inputs()
    index, boxes, tokens = objects()
    enc = lift.encode(trunk, d if depth is None else depth, K, hw)
    return lift.lift(enc, index, boxes, tokens, hw, source)


def transplant(dst, src):
    """dst gets src's weights (its own new modules keep their init)."""
    missing, unexpected = dst.load_state_dict(src.state_dict(), strict=False)
    assert not unexpected and all(k.startswith(NEW_KEYS) for k in missing)
    return dst


def test_defaults_create_no_new_parameters():
    keys = make().state_dict().keys()
    assert not [k for k in keys if k.startswith(NEW_KEYS)]
    assert make().source_drop == 0 and make().box_bias_scale is None


@torch.no_grad()
def test_zero_init_switches_start_as_the_plain_lift():
    plain = make()
    on = transplant(make(source_pool=True, source_drop=0.5, box_attn_bias=True, box_attn_bias_init=0.0), plain)
    a, b = run(plain), run(on)
    for x, y in zip(a, b):
        torch.testing.assert_close(x, y, rtol=1e-5, atol=1e-5)


@torch.no_grad()
def test_box_bias_changes_output_and_is_per_box():
    plain = make()
    on = transplant(make(box_attn_bias=True, box_attn_bias_init=3.0), plain)
    assert not torch.allclose(run(plain)[0], run(on)[0])
    # queries stay independent: one-at-a-time equals batched
    trunk, d, K, hw = inputs()
    index, boxes, tokens = objects()
    enc = on.encode(trunk, d, K, hw)
    reg = on.lift(enc, index, boxes, tokens, hw, 'detector')[0]
    for i in range(len(index)):
        r = on.lift(enc, index[i:i + 1], boxes[i:i + 1], tokens[i:i + 1], hw, 'detector')[0]
        torch.testing.assert_close(r, reg[i:i + 1], rtol=1e-5, atol=1e-5)


def test_box_cell_mask_matches_brute_force():
    hw, grid = (84, 84), (6, 6)
    boxes = torch.tensor([[1., 2, 30, 40], [20, 20, 21, 21], [0, 0, 84, 84], [70, 70, 90, 90]])
    for scale in (0.5, 1.0, 1.25):
        m = box_cell_mask(boxes, hw, grid, scale).view(-1, 6, 6)
        for q, b in enumerate(boxes.tolist()):
            cx, cy, hx, hy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2, (b[2] - b[0]) / 2 * scale, (b[3] - b[1]) / 2 * scale
            x0 = min(max(math.floor((cx - hx) / 14), 0), 5); x1 = max(min(math.ceil((cx + hx) / 14), 6), x0 + 1)
            y0 = min(max(math.floor((cy - hy) / 14), 0), 5); y1 = max(min(math.ceil((cy + hy) / 14), 6), y0 + 1)
            ref = torch.zeros(6, 6, dtype=torch.bool)
            ref[y0:y1, x0:x1] = True
            assert torch.equal(m[q], ref), (scale, q)
            assert m[q].any()


def test_attention_bias_enlarged_box_shape():
    m = box_cell_mask(torch.tensor([[28., 28, 56, 56]]), (84, 84), (6, 6), 1.25)
    assert m.shape == (1, 36) and int(m.sum()) == 16      # cells 1..4 x 1..4
    assert int(box_cell_mask(torch.tensor([[28., 28, 56, 56]]), (84, 84), (6, 6)).sum()) == 4


def test_log_anchor_is_the_box_median_with_fallbacks():
    depth = torch.full((1, 1, 6, 6), -1.)
    depth[0, 0, 2:4, 2:4] = torch.tensor([[1., 2], [4, 8]])        # centre of the full-image box
    depth[0, 0, 0, 0] = 3.
    index = torch.tensor([0, 0, 0])
    boxes = torch.tensor([[0., 0, 84, 84],        # centre half has 1,2,4,8 -> median (torch: lower) 2
                          [0., 0, 10, 10],        # only cell (0,0)=3
                          [70., 70, 84, 84]])     # no valid cell
    log_a, has = box_log_anchor(depth, index, boxes, (84, 84))
    assert has.tolist() == [True, True, False]
    torch.testing.assert_close(log_a[:2], torch.tensor([math.log(2.), math.log(3.)]))
    dense = torch.full((1, 1, 6, 6), math.log(5.))
    log_a, has = box_log_anchor(depth, index, boxes, (84, 84), dense)
    assert has.all() and math.isclose(float(log_a[2]), math.log(5.), rel_tol=1e-6)


@torch.no_grad()
def test_depth_anchor_starts_at_the_anchor_and_decodes_it():
    plain = make()
    on = transplant(make(depth_anchor=True), plain)
    trunk, d, K, hw = inputs()
    index, boxes, tokens = objects()
    enc = on.encode(trunk, d, K, hw)
    reg = on.lift(enc, index, boxes, tokens, hw, 'detector')[0]
    ref = plain.lift(plain.encode(trunk, d, K, hw), index, boxes, tokens, hw, 'detector')[0]
    log_a, has = box_log_anchor(enc.depth, index, boxes, hw)
    assert has.all()
    coder = on.box_coder
    torch.testing.assert_close(reg[:, 2], coder.depth_scale * log_a)
    # everything but the depth column is the plain readout
    torch.testing.assert_close(reg[:, [0, 1] + list(range(3, reg.shape[1]))],
                               ref[:, [0, 1] + list(range(3, ref.shape[1]))])
    decoded = coder.decode(boxes, reg, K[index])
    centre_px = (boxes[:, :2] + boxes[:, 2:]) / 2 + reg[:, :2] * coder.center_scale
    # decoded camera Z = anchor
    torch.testing.assert_close(decoded[:, 2], log_a.exp(), rtol=1e-5, atol=1e-5)
    assert torch.isfinite(centre_px).all()


def test_depth_anchor_residual_learns_log_ratio():
    """With the anchored column, regressing the coder's target makes the residual = log(gt / anchor) x scale,
    and encode -> decode recovers the GT depth."""
    on = make(depth_anchor=True).train()
    trunk, d, K, hw = inputs()
    index, boxes, tokens = objects()
    gt_z = torch.tensor([2., 3, 4, 5, 6])
    centre = (boxes[:, :2] + boxes[:, 2:]) / 2
    Ki = K[index]
    xyz = torch.stack([(centre[:, 0] - Ki[:, 0, 2]) / Ki[:, 0, 0] * gt_z, (centre[:, 1] - Ki[:, 1, 2]) / Ki[:, 1, 1] * gt_z,
                       gt_z], -1)
    boxes3d = torch.cat([xyz, torch.ones(5, 3), torch.tensor([[1., 0, 0, 0]]).expand(5, 4)], -1)
    target, _ = on.box_coder.encode(boxes, boxes3d, Ki)
    opt = torch.optim.Adam(on.depth_residual.parameters(), lr=1e-2)
    for _ in range(400):
        enc = on.encode(trunk, d, K, hw)
        reg = on.lift(enc, index, boxes, tokens, hw, 'detector')[0]
        loss = (reg[:, 2] - target[:, 2]).abs().mean()
        opt.zero_grad(); loss.backward(); opt.step()
    assert loss.item() < 0.05
    with torch.no_grad():
        enc = on.encode(trunk, d, K, hw)
        reg = on.lift(enc, index, boxes, tokens, hw, 'detector')[0]
        out = on.box_coder.decode(boxes, torch.cat([target[:, :2], reg[:, 2:3], target[:, 3:]], 1), Ki)
    torch.testing.assert_close(out[:, 2], gt_z, rtol=0.03, atol=0.)


@torch.no_grad()
def test_depth_anchor_without_any_depth_keeps_the_absolute_head():
    plain = make()
    on = transplant(make(depth_anchor=True), plain)
    trunk, d, K, hw = inputs()
    none = torch.full_like(d, -1.)
    torch.testing.assert_close(run(on, none)[0], run(plain, none)[0])


def test_source_drop_rate_and_eval_keeps_tokens():
    torch.manual_seed(0)
    lift = make(source_drop=0.5)
    # make the source term large so dropping is visible, and everything else zero
    with torch.no_grad():
        for p in lift.token2emb.parameters():
            p.fill_(1.)
    trunk, d, K, hw = inputs()
    Q = 4000
    index = torch.zeros(Q, dtype=torch.long)
    boxes = torch.tensor([[10., 10, 40, 40]]).expand(Q, 4)
    tokens = torch.ones(Q, 16)
    enc = lift.encode(trunk, d, K, hw)
    lift.train()
    reg = lift.lift(enc, index, boxes, tokens, hw, 'detector')[0].detach()
    rows = torch.unique(reg.round(decimals=4), dim=0)
    assert len(rows) == 2                                      # kept vs dropped
    kept = (reg - reg[0]).abs().sum(1) < 1e-4
    frac = kept.float().mean().item()
    assert 0.45 < frac < 0.55
    lift.eval()
    with torch.no_grad():
        reg = lift.lift(enc, index, boxes, tokens, hw, 'detector')[0]
    assert (reg - reg[0]).abs().max() < 1e-5                   # eval: never dropped


def test_source_drop_with_drop_makes_sources_equal():
    lift = make(source_drop=0.5).train()
    trunk, d, K, hw = inputs()
    index, boxes, tokens = objects()
    enc = lift.encode(trunk, d, K, hw)
    lift.source_drop = 0.999999
    a = lift.lift(enc, index, boxes, tokens, hw, 'detector')[0]
    b = lift.lift(enc, index, boxes, tokens, hw, 'tracker')[0]
    torch.testing.assert_close(a, b)


def test_source_pool_trains_and_reaches_encoder():
    lift = make(source_pool=True).train()
    trunk, d, K, hw = inputs()
    index, boxes, tokens = objects()
    enc = lift.encode(trunk, d, K, hw)
    reg, conf = lift.lift(enc, index, boxes, tokens, hw, 'detector')
    (reg.sum() + conf.sum()).backward()
    assert lift.pool2emb[1].weight.grad is not None and lift.pool2emb[1].weight.grad.abs().sum() > 0


def test_switches_backward_with_all_on():
    lift = make(depth_anchor=True, source_pool=True, source_drop=0.5, box_attn_bias=True).train()
    reg, conf = run(lift)
    (reg.sum() + conf.sum()).backward()
    assert lift.box_bias_scale.grad is not None and lift.box_bias_scale.grad.abs().sum() > 0
    assert lift.depth_residual[-1].weight.grad.abs().sum() > 0


def test_depth_anchor_rejects_scale_head():
    with pytest.raises(ValueError):
        make(depth_anchor=True, scale_head=True)


def test_empty_query_set():
    lift = make(depth_anchor=True, source_pool=True, source_drop=0.5, box_attn_bias=True)
    trunk, d, K, hw = inputs()
    enc = lift.encode(trunk, d, K, hw)
    reg, conf = lift.lift(enc, torch.zeros(0, dtype=torch.long), torch.zeros(0, 4), torch.zeros(0, 16), hw, 'tracker')
    assert reg.shape == (0, lift.box_coder.reg_dims) and conf.shape == (0, 1)


def test_build_load_tolerates_missing_head_switch_keys():
    from wilddet3d.unified import build
    assert all(k in build.HEAD_NEW for k in NEW_KEYS)
