"""mask_cond (UNIFIED_MASK_COND): the object's predicted 2D mask as a condition of the Boxer readout (CPU)."""
import pytest
import torch

from wilddet3d.unified.lift3d import MASK_EMB_SIDE, UnifiedLift3D, mask_cell_fraction, mask_in_box
from wilddet3d.unified.lingbot_lift import LingbotLift

from test_unified_lingbot import FakeBackend, G, HW
from test_unified_mask_anchor import readout as _readout, scene


def readout(lift, depth):
    torch.manual_seed(5)                 # same random image / trunk for every model compared
    return _readout(lift, depth)

NEW = ('mask_bias_scale', 'mask2emb.')


def test_mask_cell_fraction_and_crop():
    m = torch.zeros(1, 84, 84, dtype=torch.bool)
    m[0, 0:14, 0:7] = True                                   # half of cell (0, 0)
    frac = mask_cell_fraction(m, (6, 6))
    assert frac.shape == (1, 36) and abs(float(frac[0, 0]) - 0.5) < 1e-6 and float(frac[0, 1:].sum()) == 0
    logits = torch.full((1, 168, 168), -5.)                  # any resolution, logits
    logits[0, 0:28, 0:14] = 5.
    torch.testing.assert_close(mask_cell_fraction(logits, (6, 6)), frac)
    full = torch.ones(2, 84, 84, dtype=torch.bool)
    crop = mask_in_box(full, torch.tensor([[10., 10., 50., 70.], [0., 0., 84., 84.]]), (84, 84))
    assert crop.shape == (2, MASK_EMB_SIDE ** 2) and float(crop.min()) > 0.99
    left = torch.zeros(1, 84, 84, dtype=torch.bool)
    left[0, :, :42] = True                                    # left half of the box [0, 84]
    c = mask_in_box(left, torch.tensor([[0., 0., 84., 84.]]), (84, 84)).view(MASK_EMB_SIDE, MASK_EMB_SIDE)
    assert float(c[:, :MASK_EMB_SIDE // 2].min()) > 0.99 and float(c[:, MASK_EMB_SIDE // 2:].max()) < 0.01


def make(mode, **kw):
    torch.manual_seed(0)
    return LingbotLift(backend=FakeBackend(), readout='boxer', head_opts=dict(depth_anchor=True, mask_cond=mode),
                       **kw).eval()


@pytest.mark.parametrize('mode', ['bias', 'emb', 'both'])
def test_zero_init_starts_as_the_plain_readout_and_learns(mode):
    plain, lift = make('off'), make(mode)
    missing, unexpected = lift.load_state_dict(plain.state_dict(), strict=False)
    assert not unexpected and missing and all(k.startswith('readout3d.' + n) for k in missing for n in NEW if k.startswith('readout3d.' + n[:5]))
    assert lift.wants_masks('tracker') and lift.wants_masks('detector') and not plain.wants_masks('tracker')
    depth, mask = scene()
    boxes, index, tokens = torch.tensor([[10., 10., 52., 52.]]), torch.tensor([0]), torch.randn(1, 256)
    with torch.no_grad():
        ref = plain.lift(readout(plain, depth), index, boxes, tokens, HW, 'tracker')[0]
        got = lift.lift(readout(lift, depth), index, boxes, tokens, HW, 'tracker', masks=mask)[0]
    torch.testing.assert_close(got, ref)
    lift.train()
    reg, conf = lift.lift(readout(lift, depth), index, boxes, tokens, HW, 'tracker', masks=mask)
    (reg.sum() + conf.sum()).backward()
    r = lift.readout3d
    if mode in ('bias', 'both'):
        assert r.mask_bias_scale.grad.abs().sum() > 0
    if mode in ('emb', 'both'):
        assert r.mask2emb[-1].weight.grad.abs().sum() > 0


@torch.no_grad()
def test_the_mask_changes_the_output_once_trained_and_no_mask_means_no_term():
    lift = make('both')
    lift.readout3d.mask_bias_scale.fill_(3.0)
    lift.readout3d.mask2emb[-1].weight.normal_(0, 0.1)
    depth, mask = scene()
    enc = readout(lift, depth)
    boxes, index, tokens = torch.tensor([[10., 10., 52., 52.]]), torch.tensor([0]), torch.randn(1, 256)
    other = torch.zeros_like(mask)
    other[:, 60:90, 60:90] = True
    a = lift.lift(enc, index, boxes, tokens, HW, 'tracker', masks=mask)[0]
    b = lift.lift(enc, index, boxes, tokens, HW, 'tracker', masks=other)[0]
    assert not torch.allclose(a, b)
    plain = make('off')
    plain.load_state_dict(lift.state_dict(), strict=False)
    torch.testing.assert_close(lift.lift(enc, index, boxes, tokens, HW, 'tracker')[0],
                               plain.lift(readout(plain, depth), index, boxes, tokens, HW, 'tracker')[0])


@torch.no_grad()
def test_mask_bias_combines_with_the_box_bias():
    torch.manual_seed(0)
    lift = UnifiedLift3D(feat_dim=8, token_dim=16, dim=64, in_depth=1, cross_depth=2, box_attn_bias=True,
                         mask_cond='bias').eval()
    enc = lift.encode(torch.randn(1, 8, 6, 6), torch.rand(1, 1, 6, 6) + 1,
                      torch.tensor([[[50., 0, 42], [0, 50., 42], [0, 0, 1]]]), (84, 84))
    m = torch.zeros(1, 84, 84, dtype=torch.bool)
    m[0, 20:40, 20:40] = True
    args = (enc, torch.tensor([0]), torch.tensor([[10., 10., 50., 50.]]), torch.randn(1, 16), (84, 84), 'tracker')
    base = lift.lift(*args)[0]
    torch.testing.assert_close(lift.lift(*args, masks=m)[0], base)     # mask scale 0: only the box bias acts
    lift.mask_bias_scale.fill_(2.0)
    assert not torch.allclose(lift.lift(*args, masks=m)[0], base)
    with pytest.raises(ValueError, match='masks for'):
        lift.lift(*args, masks=m.expand(2, -1, -1))


def test_validation():
    with pytest.raises(ValueError, match='mask_cond must be'):
        UnifiedLift3D(feat_dim=8, token_dim=16, dim=64, mask_cond='shape')
    with pytest.raises(ValueError, match='readout=boxer'):
        LingbotLift(backend=FakeBackend(), head_opts=dict(mask_cond='bias'))
    from wilddet3d.unified.build import build_unified_s1
    with pytest.raises(ValueError, match='mask_cond'):
        build_unified_s1(depth_backend='boxer', mask_cond='bias')
