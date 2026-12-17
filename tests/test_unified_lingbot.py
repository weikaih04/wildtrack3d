"""depth_backend='lingbot' (wilddet3d/unified/lingbot_lift.py): WildDet3D's depth conditioning on SAM3.1.

Fast tests use a stand-in LingBot backend (CPU, no checkpoints). Tests marked ``real`` load the WildDet3D
checkpoint and check the component equivalence with WildDet3D's own backend / head (CPU, ~minutes).
"""
import os
from pathlib import Path

import pytest
import torch

from wilddet3d.unified.lingbot_lift import (
    DepthEncoding, LingbotLift, WILDDET3D_CKPT, depth_from_patches, pool_to_grid, sam_to_imagenet,
    wilddet3d_depth_state, IMAGENET_MEAN, IMAGENET_STD)

G = 7          # latent grid side of the stand-in backend
HW = (G * 14, G * 14)


class FakeBackend(torch.nn.Module):
    """forward_test with LingbotDepthBackend's output keys; latents depend on image and depth."""

    is_ray_aware = False

    def __init__(self):
        super().__init__()
        self.proj = torch.nn.Linear(4, 256)
        self.calls = []

    def forward_test(self, images, depth_feats, intrinsics, image_hw, depth_gt=None, padding=None):
        self.calls.append(dict(depth=None if depth_gt is None else depth_gt.clone(), padding=padding))
        B = len(images)
        d = torch.zeros(B, 1, *image_hw) if depth_gt is None else depth_gt
        x = torch.cat([torch.nn.functional.adaptive_avg_pool2d(images, G),
                       torch.nn.functional.adaptive_avg_pool2d(d, G)], 1)          # [B,4,G,G]
        latents = self.proj(x.flatten(2).transpose(1, 2))
        return dict(depth_latents=latents.detach(), depth_map=torch.full((B, 1, *image_hw), 2.0),
                    ray_intrinsics=intrinsics, ray_image_hw=image_hw, ray_downsample=14,
                    aux=dict(depth_latents_hw=(G, G)))


def make_lift(**kw):
    torch.manual_seed(0)
    lift = LingbotLift(backend=FakeBackend(), **kw).eval()
    with torch.no_grad():            # make the head's prompt layers non-trivial
        for p in lift.head.parameters():
            p.add_(torch.randn_like(p) * 0.05)
    return lift


def encoding(lift, B=2, seed=1):
    g = torch.Generator().manual_seed(seed)
    images = torch.randn(B, 3, *HW, generator=g)
    K = torch.tensor([[60., 0, HW[1] / 2], [0, 60., HW[0] / 2], [0, 0, 1]]).expand(B, 3, 3)
    return lift.encode(images, None, K, HW)


# ----------------------------------------------------------------------------- inputs
def test_sam_to_imagenet():
    x = torch.rand(2, 3, 5, 6)
    sam = (x - 0.5) / 0.5
    mean, std = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
    torch.testing.assert_close(sam_to_imagenet(sam), (x - mean) / std)


def test_depth_from_patches_fills_cells_and_clears_padding():
    depth = torch.tensor([[[[1., -1.], [3., 4.]]]])
    coverage = torch.tensor([[[[1., 1.], [0., 1.]]]])
    full = depth_from_patches(depth, coverage, (4, 4), padding=[0, 1, 0, 0])
    expect = torch.tensor([[1., 1., 0., 0.], [1., 1., 0., 0.], [0., 0., 4., 0.], [0., 0., 4., 0.]])
    torch.testing.assert_close(full[0, 0], expect)


def test_pool_to_grid_ignores_invalid():
    d = torch.tensor([[[[2., 0., 4., 4.], [0., 0., 4., 4.]]]])
    torch.testing.assert_close(pool_to_grid(d, (1, 2))[0, 0], torch.tensor([[2., 4.]]))


def test_depth_policy_rates_and_clip_consistency():
    lift = make_lift(depth_policy=(0.7, 0.2))
    g = torch.Generator().manual_seed(0)
    d = torch.rand(1, 1, 28, 28) + 1
    modes = []
    for _ in range(2000):
        out = lift.apply_depth_policy(d, g)[0]
        frac = float((out > 0).float().mean())
        modes.append('mono' if frac == 0 else 'full' if frac == 1 else 'masked')
    rate = {m: modes.count(m) / len(modes) for m in ('mono', 'masked', 'full')}
    assert abs(rate['mono'] - 0.7) < 0.04 and abs(rate['masked'] - 0.2) < 0.04 and abs(rate['full'] - 0.1) < 0.03
    clip = (torch.rand(8, 1, 28, 28) + 1)
    for seed in range(30):
        out = lift.apply_depth_policy(clip, torch.Generator().manual_seed(seed), shared=True)
        valid = out > 0
        assert all(torch.equal(valid[0], valid[t]) for t in range(8))   # one mode and one mask per clip


def test_encode_passes_padding_and_monocular_as_none():
    lift = make_lift()
    images = torch.randn(2, 3, *HW)
    K = torch.eye(3).expand(2, 3, 3)
    lift.encode(images, torch.zeros(2, 1, *HW), K, HW, padding=[1, 2, 3, 4])
    call = lift.backend.calls[-1]
    assert call['depth'] is None and call['padding'] == [[1, 2, 3, 4]] * 2
    enc = lift.encode(images, torch.ones(2, 1, *HW), K, HW)
    assert enc.tokens.shape == (2, G * G, 256) and enc.rays.shape == (2, G * G, 81)
    assert enc.depth.shape == (2, 1, G, G) and enc.hw == (G, G)


# ----------------------------------------------------------------------------- fusion
def test_fusion_starts_at_zero_and_is_not_in_place():
    lift = make_lift()
    enc = encoding(lift)
    fpn = [torch.randn(2, 256, 2 * G, 2 * G), torch.randn(2, 256, G, G)]
    keep = [f.clone() for f in fpn]
    fused = lift.fuse(fpn, enc)
    for a, b in zip(fused, keep):
        torch.testing.assert_close(a, b)
    with torch.no_grad():
        lift.fusion.proj.weight.normal_()
    fused = lift.fuse(fpn, enc)
    assert not torch.allclose(fused[0], keep[0])
    for a, b in zip(fpn, keep):
        assert torch.equal(a, b)


# ----------------------------------------------------------------------------- 3D readout
def test_detect_equals_head_branch0_single_forward():
    lift = make_lift()
    enc = encoding(lift)
    queries = torch.randn(3, 5, 256)
    img_ids = torch.tensor([0, 1, 1])
    reg, conf = lift.detect(enc, img_ids, queries)
    for n in range(3):
        r, c = lift.head.single_forward(0, queries[n:n+1], enc.rays[img_ids[n]][None], enc.tokens[img_ids[n]][None])
        torch.testing.assert_close(reg[n], r[0])
        torch.testing.assert_close(conf[n], c[0])


def test_tracker_lift_identity_projection_matches_detector_path():
    lift = make_lift()
    enc = encoding(lift)
    tokens = torch.randn(4, 256)
    index = torch.tensor([0, 0, 1, 1])
    boxes = torch.zeros(4, 4)
    reg_t, conf_t = lift.lift(enc, index, boxes, tokens, HW, 'tracker')
    # identity init: the tracker token is the query; one query set per image (objects attend each other)
    for b in (0, 1):
        sel = index == b
        r, c = lift.head.single_forward(0, tokens[sel][None], enc.rays[b:b+1], enc.tokens[b:b+1])
        torch.testing.assert_close(reg_t[sel], r[0])
        torch.testing.assert_close(conf_t[sel], c[0])


def test_box_query_starts_as_plain_lift_and_learns_box_position():
    plain, boxq = make_lift(), make_lift(box_query=True)
    boxq.load_state_dict(plain.state_dict(), strict=False)
    enc = encoding(plain)
    tokens = torch.randn(3, 256)
    index = torch.tensor([0, 0, 1])
    boxes = torch.tensor([[0., 0., 20., 30.], [50., 40., 90., 90.], [10., 60., 40., 95.]])
    for src in ('tracker', 'detector'):
        torch.testing.assert_close(boxq.lift(enc, index, boxes, tokens, HW, src)[0],
                                   plain.lift(enc, index, boxes, tokens, HW, src)[0])   # zero-init: no change
    boxq.train()
    reg, conf = boxq.lift(enc, index, boxes, tokens, HW, 'tracker')
    reg.sum().backward()
    assert boxq.box2emb[-1].weight.grad.abs().sum() > 0
    feats = boxq._box_features(enc, index, boxes, HW)
    assert feats.shape == (3, boxq.box2emb[0].in_features) and torch.isfinite(feats).all()
    assert not torch.equal(feats[0], feats[1])                     # different boxes -> different inputs


@pytest.mark.parametrize('position', ['after', 'before'])
def test_memory_position(position):
    lift = make_lift(memory_position=position)
    enc = encoding(lift)
    tokens = torch.randn(3, 256)
    index = torch.zeros(3, dtype=torch.long)
    seen = []

    def memory(q):
        seen.append(q.clone())
        return q + 1.0

    reg, conf, h = lift.lift(enc, index, torch.zeros(3, 4), tokens, HW, 'tracker', memory=memory, return_features=True)
    assert len(seen) == 1
    if position == 'before':
        torch.testing.assert_close(seen[0], tokens)        # read before any prompt
    else:
        plain = lift.lift(enc, index, torch.zeros(3, 4), tokens, HW, 'tracker', return_features=True)[2]
        torch.testing.assert_close(seen[0], plain)          # read after the depth prompt
        torch.testing.assert_close(h, plain + 1.0)


def test_empty_queries_keep_a_graph():
    lift = make_lift()
    lift.train()
    enc = encoding(lift)
    reg, conf, h = lift.lift(enc, torch.zeros(0, dtype=torch.long), torch.zeros(0, 4), torch.zeros(0, 256),
                             HW, 'tracker', return_features=True)
    assert reg.shape == (0, lift.box_coder.reg_dims) and conf.shape == (0, 1) and h.shape == (0, 256)
    (reg.sum() + conf.sum() + lift.zero_anchor()).backward()
    assert lift.token2emb['tracker'].weight.grad is not None


def test_backend_stays_frozen_and_eval():
    lift = make_lift()
    lift.train()
    assert not lift.backend.training
    assert not any(p.requires_grad for p in lift.backend.parameters())


def test_bf16_lingbot_gets_fp32_layernorms_with_the_same_weights():
    from wilddet3d.model import Fp32LayerNorm

    def backend():
        b = FakeBackend()
        b.norm = torch.nn.Sequential(torch.nn.LayerNorm(8))
        return b
    fp32 = LingbotLift(backend=backend())
    assert type(fp32.backend.norm[0]) is torch.nn.LayerNorm                     # fp32 path unchanged
    bf16 = LingbotLift(backend=backend(), lingbot_fp32=False)
    assert type(bf16.backend.norm[0]) is Fp32LayerNorm
    assert fp32.state_dict().keys() == bf16.state_dict().keys()                 # checkpoints load either way
    x = torch.randn(3, 8) * 300
    with torch.autocast('cpu', dtype=torch.bfloat16):
        y = bf16.backend.norm(x.bfloat16())
    assert y.dtype == torch.bfloat16 and torch.isfinite(y).all()


def test_memory3d_dims():
    lift = make_lift(memory3d='points')
    assert lift.mem3d is not None and lift.mem3d.dim == 256


# ----------------------------------------------------------------------------- checkpoint mapping
def test_state_mapping_keeps_branch0_only():
    state = {'geometry_backend.encoder.w': torch.zeros(1), 'early_depth_fusion.proj.weight': torch.zeros(1),
             'bbox3d_head.reg_branches.0.0.weight': torch.zeros(1), 'bbox3d_head.reg_branches.3.0.weight': torch.ones(1),
             'bbox3d_head.prompt_depth.0.norm1.weight': torch.zeros(1), 'sam3.x': torch.zeros(1)}
    path = Path(os.environ.get('PYTEST_TMP', '/tmp')) / f'wd3d_map_{os.getpid()}.pt'
    torch.save(state, path)
    try:
        out = wilddet3d_depth_state(path)
        assert set(out) == {'backend.encoder.w', 'fusion.proj.weight', 'head.reg_branches.0.0.weight',
                            'head.prompt_depth.0.norm1.weight'}
        assert 'fusion.proj.weight' not in wilddet3d_depth_state(path, fusion=False)
    finally:
        path.unlink()


# ----------------------------------------------------------------------------- real checkpoint (slow)
real = pytest.mark.skipif(not WILDDET3D_CKPT.exists() or os.environ.get('UNIFIED_REAL_TESTS') != '1',
                          reason='set UNIFIED_REAL_TESTS=1 (loads the WildDet3D checkpoint, CPU)')


@real
def test_real_component_equivalence_with_wilddet3d():
    """LingbotLift with the WildDet3D weights == WildDet3D's own backend + head branch 0 (+ fusion)."""
    from wilddet3d.unified.lingbot_lift import _lingbot_import_path, load_wilddet3d_depth
    from wilddet3d.depth.depth_fusion import EarlyDepthFusionLingbot
    from wilddet3d.head import Det3DHead, Det3DCoder
    _lingbot_import_path()
    from wilddet3d.depth import LingbotDepthBackend
    torch.manual_seed(0)
    lift = LingbotLift().eval()
    load_wilddet3d_depth(lift, fusion_init='wilddet3d')
    # WildDet3D's modules exactly as wilddet3d/inference.py::build_model builds them
    state = torch.load(str(WILDDET3D_CKPT), map_location='cpu', weights_only=False)
    state = state.get('state_dict', state)
    ref_backend = LingbotDepthBackend(pretrained_model='robbyant/lingbot-depth-postrain-dc-vitl14', num_tokens=2400,
                                      target_latent_dim=256, detach_depth_latents=True, encoder_freeze_blocks=21).eval()
    ref_backend.load_state_dict({k[len('geometry_backend.'):]: v for k, v in state.items()
                                 if k.startswith('geometry_backend.')}, strict=True)
    ref_head = Det3DHead(embed_dims=256, box_coder=Det3DCoder(canonical_rotation=True), use_camera_prompt=True,
                         depth_latent_dim=256, use_depth_prompt=True).eval()
    ref_head.load_state_dict({k[len('bbox3d_head.'):]: v for k, v in state.items() if k.startswith('bbox3d_head.')},
                             strict=True)
    ref_fusion = EarlyDepthFusionLingbot(256, 256, zero_init=True).eval()
    ref_fusion.load_state_dict({k[len('early_depth_fusion.'):]: v for k, v in state.items()
                                if k.startswith('early_depth_fusion.')}, strict=True)
    g = torch.Generator().manual_seed(0)
    H = W = 336
    pad = [0, 0, 28, 28]
    images = torch.randn(1, 3, H, W, generator=g) * 0.5
    depth = torch.rand(1, 1, H, W, generator=g) * 4 + 1
    depth[..., :28, :] = 0
    depth[..., H - 28:, :] = 0
    K = torch.tensor([[[300., 0, W / 2], [0, 300., H / 2], [0, 0, 1]]])
    with torch.no_grad():
        for d in (None, depth):
            enc = lift.encode(images, d, K, (H, W), [pad])
            ref = ref_backend.forward_test(images, None, K, (H, W), depth_gt=d, padding=[pad])
            torch.testing.assert_close(enc.tokens, ref['depth_latents'], atol=1e-5, rtol=1e-5)
            rays = ref_head.get_camera_embeddings(ref['ray_intrinsics'], ref['ray_image_hw'], ref['ray_downsample'])
            torch.testing.assert_close(enc.rays, rays)
            q = torch.randn(1, 7, 256, generator=g)
            reg, conf = lift.detect(enc, torch.tensor([0]), q)
            r, c = ref_head.single_forward(0, q, rays, ref['depth_latents'])
            torch.testing.assert_close(reg, r, atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(conf, c, atol=1e-5, rtol=1e-5)
            fpn = [torch.randn(1, 256, 2 * enc.hw[0], 2 * enc.hw[1], generator=g)]
            torch.testing.assert_close(lift.fuse(fpn, enc)[0],
                                       ref_fusion(visual_feats=fpn, depth_latents=ref['depth_latents'],
                                                  depth_latents_hw=ref['aux']['depth_latents_hw'])[0])


# ----------------------------------------------------------------------------- S2 stream depth source
def test_stream_encode_prefers_depth_full():
    from types import SimpleNamespace
    from wilddet3d.unified.s2 import UnifiedStream
    lift = make_lift()
    model = SimpleNamespace(lift=lift, training=False, generator=torch.Generator().manual_seed(0),
                            vision=SimpleNamespace(encode=lambda images, detector=True: 'features'))
    stream = UnifiedStream(model)
    T = 2
    images = torch.randn(T, 3, *HW)
    K = torch.eye(3).expand(T, 3, 3)
    patches = torch.full((T, 1, G, G), 3.0)
    full = torch.zeros(T, 1, *HW)
    full[..., 10:20, 10:20] = 5.0
    spec = {'padding': [0, 0, 14, 14]}
    features, enc = stream.encode(images, patches, torch.ones_like(patches), K, spec, full)
    assert features == 'features'
    torch.testing.assert_close(lift.backend.calls[-1]['depth'], full)
    assert lift.backend.calls[-1]['padding'] == [[0, 0, 14, 14]] * T
    stream.encode(images, patches, torch.ones_like(patches), K, spec)      # no map: the 72x72 cells
    got = lift.backend.calls[-1]['depth']
    assert float(got[..., 14:HW[0] - 14, :].min()) == 3.0 and float(got[..., :14, :].max()) == 0.0


# ----------------------------------------------------------------------------- readout 'boxer'
def test_boxer_readout_uses_lingbot_depth_and_box_queries():
    torch.manual_seed(0)
    lift = LingbotLift(backend=FakeBackend(), readout='boxer').eval()
    assert not any(k.startswith(('head.', 'token2emb.')) for k in lift.state_dict())      # head only via readout3d
    assert lift.head is lift.readout3d.head and lift.box_coder is lift.readout3d.box_coder
    images = torch.randn(2, 3, *HW)
    K = torch.tensor([[60., 0, HW[1] / 2], [0, 60., HW[0] / 2], [0, 0, 1]]).expand(2, 3, 3)
    enc = lift.encode(images, None, K, HW, padding=[[0, 0, 14, 14], [0, 0, 0, 0]])
    assert enc.rays is None and enc.depth_map.shape == (2, 1, *HW)
    assert float(enc.depth_map[0, 0, :14].abs().sum()) == 0 and float(enc.depth_map[1].min()) > 0   # centre pad cleared
    seen = {}
    real_encode = lift.readout3d.encode
    lift.readout3d.encode = lambda trunk, depth, *a, **kw: seen.setdefault('depth', depth) is not None and real_encode(trunk, depth, *a, **kw)
    trunk = torch.randn(2, 1024, G, G)
    enc = lift.readout_encode(enc, trunk, K, HW)
    torch.testing.assert_close(seen['depth'][1], torch.full((1, G, G), 2.0))      # LingBot's map pooled to the trunk grid
    assert float(seen['depth'][0, 0, 0].max()) == -1.                           # padded cells: missing
    boxes = torch.tensor([[0., 20., 30., 60.], [40., 30., 90., 90.], [10., 20., 50., 95.]])
    index = torch.tensor([0, 1, 1])
    tokens = torch.randn(3, 256)
    for src in ('tracker', 'detector'):
        reg, conf = lift.lift(enc, index, boxes, tokens, HW, src)
        ref = lift.readout3d.lift(enc.readout, index, boxes, tokens, HW, src)
        torch.testing.assert_close(reg, ref[0])
        assert reg.shape == (3, lift.box_coder.reg_dims) and conf.shape == (3, 1)
    with pytest.raises(RuntimeError):
        lift.detect(enc, torch.tensor([0]), torch.randn(1, 2, 256))
    lift.train()
    reg, conf = lift.lift(enc, index, boxes, tokens, HW, 'tracker')
    (reg.sum() + conf.sum() + lift.zero_anchor()).backward()
    assert lift.readout3d.token2emb['tracker'].weight.grad.abs().sum() > 0


def test_boxer_readout_latents_start_as_plain_readout_and_learn():
    """readout_latents: LingBot latents into the Boxer readout's input tokens, zero-init (= plain readout)."""
    torch.manual_seed(0)
    plain = LingbotLift(backend=FakeBackend(), readout='boxer').eval()
    lift = LingbotLift(backend=FakeBackend(), readout='boxer', readout_latents=True).eval()
    missing, unexpected = lift.load_state_dict(plain.state_dict(), strict=False)
    assert not unexpected and missing and all(k.startswith('latent2emb.') for k in missing)
    images = torch.randn(2, 3, *HW)
    K = torch.tensor([[60., 0, HW[1] / 2], [0, 60., HW[0] / 2], [0, 0, 1]]).expand(2, 3, 3)
    trunk = torch.randn(2, 1024, G, G)
    boxes = torch.tensor([[0., 20., 30., 60.], [40., 30., 90., 90.], [10., 20., 50., 95.]])
    index, tokens = torch.tensor([0, 1, 1]), torch.randn(3, 256)
    outs = []
    for m in (plain, lift):
        enc = m.readout_encode(m.encode(images, None, K, HW), trunk, K, HW)
        outs.append(m.lift(enc, index, boxes, tokens, HW, 'tracker')[0])
    torch.testing.assert_close(outs[0], outs[1])
    lift.train()
    enc = lift.readout_encode(lift.encode(images, None, K, HW), trunk, K, HW)
    reg, conf = lift.lift(enc, index, boxes, tokens, HW, 'tracker')
    (reg.sum() + conf.sum()).backward()
    assert lift.latent2emb[1].weight.grad.abs().sum() > 0
    with torch.no_grad():
        lift.latent2emb[1].weight.normal_(0, 0.1)
    lift.eval()
    enc = lift.readout_encode(lift.encode(images, None, K, HW), trunk, K, HW)
    assert not torch.allclose(lift.lift(enc, index, boxes, tokens, HW, 'tracker')[0], outs[0])
