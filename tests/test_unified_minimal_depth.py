"""Minimal depth conditioning: the depth reaches the 3D readout only as (1) LingBot latents added to
its image tokens and (2) the explicit depth anchor the head predicts a delta from. Switches: detector_fusion=False,
token_depth=False, depth_tokens / depth_query off (CPU, stand-in LingBot backend)."""
import math

import pytest
import torch

from wilddet3d.head.boxer_lift import BoxerLift
from wilddet3d.unified.build import adapt_readout_state
from wilddet3d.unified.lift3d import UnifiedLift3D
from wilddet3d.unified.lingbot_lift import LingbotLift

from test_unified_lingbot import FakeBackend, G, HW
from test_unified_mask_anchor import OBJ, readout, scene


def test_boxer_lift_without_the_depth_column():
    torch.manual_seed(0)
    on, off = BoxerLift(8, dim=64, in_depth=1, cross_depth=1), BoxerLift(8, dim=64, in_depth=1, cross_depth=1, with_depth=False)
    assert on.in_dim == 8 + 1 + 6 and off.in_dim == 8 + 6
    feats, depth = torch.randn(2, 8, 6, 6), torch.rand(2, 1, 6, 6) + 1
    K = torch.tensor([[50., 0, 42], [0, 50., 42], [0, 0, 1]]).expand(2, 3, 3)
    t_on, t_off = on.tokens(feats, depth, K, (84, 84)), off.tokens(feats, depth, K, (84, 84))
    torch.testing.assert_close(t_off, torch.cat([t_on[..., :8], t_on[..., 9:]], -1))
    assert off.encode(feats, depth, K, (84, 84)).shape == (2, 36, 64)


def lift3d(**kw):
    torch.manual_seed(0)
    return UnifiedLift3D(feat_dim=8, token_dim=16, dim=64, in_depth=1, cross_depth=2, **kw).eval()


@torch.no_grad()
def test_adapt_drops_the_depth_column_and_absent_optional_modules():
    full = lift3d(depth_tokens=True, depth_query=True)
    minimal = lift3d(token_depth=False)
    state = adapt_readout_state(full.state_dict(), minimal.state_dict())
    assert not any(k.startswith(('depth2emb.', 'boxdepth2emb.')) for k in state)
    missing, unexpected = minimal.load_state_dict(state, strict=False)
    assert not missing and not unexpected
    # with zero patch depth the dropped column contributed nothing: the token projections agree
    trunk, K = torch.randn(1, 8, 6, 6), torch.eye(3)[None] * 50
    K[0, 2, 2] = 1
    K[0, :2, 2] = 42
    zero = torch.zeros(1, 1, 6, 6)
    a = full.boxer.input2emb(full.boxer.tokens(trunk, zero, K, (84, 84)))
    b = minimal.boxer.input2emb(minimal.boxer.tokens(trunk, zero, K, (84, 84)))
    torch.testing.assert_close(a, b)


def minimal_lift(**kw):
    torch.manual_seed(0)
    return LingbotLift(backend=FakeBackend(), readout='boxer', readout_token_depth=False, readout_depth_tokens=False,
                       readout_depth_query=False, readout_latents=True, head_opts=dict(depth_anchor=True),
                       mask_anchor='all', detector_fusion=False, **kw).eval()


def test_minimal_lift_has_only_the_two_depth_paths():
    lift = minimal_lift()
    keys = lift.state_dict().keys()
    assert not any(k.startswith(('fusion.', 'readout3d.depth2emb.', 'readout3d.boxdepth2emb.')) for k in keys)
    assert any(k.startswith('latent2emb.') for k in keys) and any(k.startswith('readout3d.depth_residual.') for k in keys)
    assert lift.readout3d.boxer.in_dim == 1024 + 6
    fpn = [torch.randn(1, 256, 8, 8)]
    assert lift.fuse(fpn, None) is fpn                       # SAM3.1 FPN untouched
    from wilddet3d.unified.lingbot_lift import load_wilddet3d_depth
    with pytest.raises(ValueError, match='detector_fusion'):
        load_wilddet3d_depth(lift, fusion_init='wilddet3d')


def test_minimal_lift_depth_is_anchor_plus_delta():
    lift = minimal_lift()
    depth, mask = scene()
    enc = readout(lift, depth)
    boxes, index, tokens = torch.tensor([[10., 10., 52., 52.]]), torch.tensor([0]), torch.randn(1, 256)
    with torch.no_grad():
        for source in ('detector', 'tracker'):
            reg = lift.lift(enc, index, boxes, tokens, HW, source, masks=mask)[0]
            assert math.isclose(float(reg[0, 2]), lift.box_coder.depth_scale * math.log(OBJ), abs_tol=1e-5)
    lift.train()
    reg, conf = lift.lift(enc, index, boxes, tokens, HW, 'tracker', masks=mask)
    (reg.sum() + conf.sum()).backward()
    assert lift.readout3d.depth_residual[-1].weight.grad.abs().sum() > 0
    assert lift.latent2emb[1].weight.grad.abs().sum() > 0


def test_builder_validation():
    from wilddet3d.unified.build import build_unified_s1
    with pytest.raises(ValueError, match='detector_fusion'):
        build_unified_s1(depth_backend='boxer', detector_fusion=False)
