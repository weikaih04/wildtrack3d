"""mask_anchor (UNIFIED_MASK_ANCHOR): the depth anchor from LingBot's full-resolution depth inside the predicted
mask instead of the 72x72 patch means over the box (CPU, stand-in LingBot backend)."""
import math

import pytest
import torch

from wilddet3d.unified.lift3d import UnifiedLift3D
from wilddet3d.unified.lingbot_lift import LingbotLift, mask_log_anchor

from test_unified_lingbot import FakeBackend, G, HW

OBJ, BG = 2.0, 5.0
SQUARE = (17, 45)                 # object pixels [17, 45) in both axes: not aligned with the 14-px patches


def scene(B=1):
    depth = torch.full((B, 1, *HW), BG)
    a, b = SQUARE
    depth[:, :, a:b, a:b] = OBJ
    mask = torch.zeros(B, *HW, dtype=torch.bool)
    mask[:, a:b, a:b] = True
    return depth, mask


def test_median_inside_the_mask_ignores_background_and_edge_bleed():
    depth, mask = scene()
    a, b = SQUARE
    depth[:, :, a, a:b] = BG                      # one mislabelled edge row: background depth inside the mask
    depth[:, :, 0:14, :] = 0                      # missing depth (e.g. centre pad) never counts
    log_a, has = mask_log_anchor(depth, torch.tensor([0]), mask)
    assert bool(has[0]) and math.isclose(float(log_a[0]), math.log(OBJ), abs_tol=1e-6)


@pytest.mark.parametrize('scale', [0.25, 1.0, 4.0])
def test_any_mask_resolution(scale):
    depth, _ = scene()
    side = int(HW[0] * scale)
    m = torch.zeros(1, side, side)
    lo, hi = (int(v * scale) for v in SQUARE)
    m[:, lo + 1:hi - 1, lo + 1:hi - 1] = 3.0                   # logits
    m[m == 0] = -3.0
    log_a, has = mask_log_anchor(depth, torch.tensor([0]), m)
    assert bool(has[0]) and math.isclose(float(log_a[0]), math.log(OBJ), abs_tol=1e-6)


def test_no_anchor_for_empty_tiny_or_depthless_masks():
    depth, mask = scene(B=2)
    depth[1] = 0
    tiny = torch.zeros_like(mask[0])
    tiny[30, 30] = True
    masks = torch.stack([torch.zeros_like(mask[0]), tiny, mask[1]])
    log_a, has = mask_log_anchor(depth, torch.tensor([0, 0, 1]), masks)
    assert not has.any() and float(log_a.abs().sum()) == 0
    log_a, has = mask_log_anchor(depth, torch.tensor([], dtype=torch.long), masks[:0])
    assert log_a.shape == (0,) and has.shape == (0,)


def test_image_index_picks_each_objects_own_frame():
    depth, mask = scene(B=3)
    depth[1] *= 2
    depth[2] *= 3
    log_a, has = mask_log_anchor(depth, torch.tensor([2, 0, 1]), mask[[2, 0, 1]], chunk=2)
    assert has.all()
    torch.testing.assert_close(log_a, torch.tensor([math.log(3 * OBJ), math.log(OBJ), math.log(2 * OBJ)]))


def make(mode, **kw):
    torch.manual_seed(0)
    return LingbotLift(backend=FakeBackend(), readout='boxer', head_opts=dict(depth_anchor=True),
                       mask_anchor=mode, **kw).eval()


def readout(lift, depth):
    images = torch.randn(1, 3, *HW)
    K = torch.tensor([[60., 0, HW[1] / 2], [0, 60., HW[0] / 2], [0, 0, 1]]).expand(1, 3, 3)
    enc = lift.encode(images, None, K, HW)._replace(depth_map=depth)
    return lift.readout_encode(enc, torch.randn(1, 1024, G, G), K, HW)


@torch.no_grad()
@pytest.mark.parametrize('mode', ['off', 'tracker', 'all'])
def test_lift_uses_the_mask_anchor_per_source(mode):
    lift = make(mode)
    depth, mask = scene()
    enc = readout(lift, depth)
    boxes = torch.tensor([[10., 10., 52., 52.]])
    index, tokens = torch.tensor([0]), torch.randn(1, 256)
    scale = lift.box_coder.depth_scale
    for source in ('tracker', 'detector'):
        reg = lift.lift(enc, index, boxes, tokens, HW, source, masks=mask)[0]
        patch = lift.lift(enc, index, boxes, tokens, HW, source)[0]          # no masks: the patch anchor
        assert abs(float(patch[0, 2]) / scale - math.log(OBJ)) > 0.02        # patch means mix object and background
        if lift.uses_mask_anchor(source):
            # zero-init residual: log depth = depth_scale * log(mask anchor) exactly
            assert math.isclose(float(reg[0, 2]), scale * math.log(OBJ), abs_tol=1e-5)
            torch.testing.assert_close(reg[:, [0, 1, 3, 4, 5]], patch[:, [0, 1, 3, 4, 5]])   # only the depth changes
        else:
            torch.testing.assert_close(reg, patch)
    assert lift.uses_mask_anchor('tracker') == (mode != 'off')
    assert lift.uses_mask_anchor('detector') == (mode == 'all')


@torch.no_grad()
def test_objects_without_a_mask_anchor_keep_the_patch_anchor():
    lift = make('tracker')
    depth, mask = scene()
    enc = readout(lift, depth)
    boxes = torch.tensor([[10., 10., 52., 52.], [10., 10., 52., 52.]])
    index, tokens = torch.tensor([0, 0]), torch.randn(2, 256)
    masks = torch.stack([mask[0], torch.zeros_like(mask[0])])                 # 2nd object: empty mask
    reg = lift.lift(enc, index, boxes, tokens, HW, 'tracker', masks=masks)[0]
    patch = lift.lift(enc, index, boxes, tokens, HW, 'tracker')[0]
    assert math.isclose(float(reg[0, 2]), lift.box_coder.depth_scale * math.log(OBJ), abs_tol=1e-5)
    torch.testing.assert_close(reg[1], patch[1])


def test_residual_still_trains_with_the_mask_anchor():
    lift = make('tracker').train()
    depth, mask = scene()
    enc = readout(lift, depth)
    reg, conf = lift.lift(enc, torch.tensor([0]), torch.tensor([[10., 10., 52., 52.]]), torch.randn(1, 256), HW,
                          'tracker', masks=mask)
    reg[:, 2].sum().backward()
    assert lift.readout3d.depth_residual[-1].weight.grad.abs().sum() > 0


def test_switch_validation():
    with pytest.raises(ValueError, match='mask_anchor must be'):
        make('box')
    with pytest.raises(ValueError, match='depth_anchor'):
        LingbotLift(backend=FakeBackend(), readout='boxer', mask_anchor='tracker')
    with pytest.raises(ValueError, match='depth_anchor'):
        LingbotLift(backend=FakeBackend(), mask_anchor='all')
    with pytest.raises(ValueError, match='external depth anchor'):
        torch.manual_seed(0)
        lift = UnifiedLift3D(feat_dim=8, token_dim=16, dim=64, in_depth=1, cross_depth=2)
        enc = lift.encode(torch.randn(1, 8, 6, 6), torch.rand(1, 1, 6, 6) + 1, torch.eye(3)[None], (84, 84))
        lift.lift(enc, torch.tensor([0]), torch.tensor([[0., 0, 20, 20]]), torch.randn(1, 16), (84, 84), 'tracker',
                  anchor=(torch.zeros(1), torch.ones(1, dtype=torch.bool)))
    from wilddet3d.unified.build import build_unified_s1
    with pytest.raises(ValueError, match='mask_anchor'):
        build_unified_s1(depth_backend='boxer', mask_anchor='tracker')
