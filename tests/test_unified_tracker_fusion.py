"""tracker_fusion (UNIFIED_TRACKER_FUSION=1): LingBot latents into the SAM3.1 tracker necks (CPU, stand-ins).

SharedFeatures.tracker_features applies the fusion to the raw interactive / propagation neck levels of one
image; LingbotLift owns a separate zero-initialised EarlyDepthFusionLingbot for it, so a model with the
switch starts exactly as the unfused tracker.
"""
from types import SimpleNamespace

import pytest
import torch

from wilddet3d.unified.lingbot_lift import LingbotLift
from wilddet3d.unified.shared_vision import SharedFeatures

from test_unified_lingbot import FakeBackend, G, HW

LEVELS = ((4 * G, 4 * G), (2 * G, 2 * G), (G, G))     # tracker neck levels, high to low resolution


class FakeTracker:
    """What SharedFeatures.tracker_features calls: backbone.forward_image (replayed) + _prepare_backbone_features."""

    def __init__(self):
        self.backbone = None

    def forward_image(self, images, **need):
        return self.backbone.forward_image(images, **need)

    def _prepare_backbone_features(self, out):
        return out


def raw_necks(B=2, share=False, seed=0):
    from sam3.model.data_misc import NestedTensor
    g = torch.Generator().manual_seed(seed)

    def neck():
        fpn = [NestedTensor(torch.randn(B, 256, *hw, generator=g), None) for hw in LEVELS]
        return dict(vision_features=fpn[-1].tensors, vision_mask=None,
                    vision_pos_enc=[torch.randn(B, 256, *hw, generator=g) for hw in LEVELS], backbone_fpn=fpn)
    inter = neck()
    return dict(interactive=inter, sam2_backbone_out=inter if share else neck())


def features(raw, B=2):
    return SharedFeatures(FakeTracker(), torch.randn(B, 3, *HW), raw, None, torch.randn(B, 1024, G, G))


def lingbot_encoding(lift, B=2, seed=1):
    g = torch.Generator().manual_seed(seed)
    images = torch.randn(B, 3, *HW, generator=g)
    K = torch.tensor([[60., 0, HW[1] / 2], [0, 60., HW[0] / 2], [0, 0, 1]]).expand(B, 3, 3)
    return lift.encode(images, None, K, HW)


def levels(out):
    return {neck: [x.tensors for x in out[neck]['backbone_fpn']] for neck in ('interactive', 'sam2_backbone_out')}


def make(**kw):
    torch.manual_seed(0)
    return LingbotLift(backend=FakeBackend(), readout='boxer', **kw).eval()


def test_off_by_default_and_own_parameters():
    plain, fused = make(), make(tracker_fusion=True)
    assert plain.tracker_fusion is None
    assert not any(k.startswith('tracker_fusion.') for k in plain.state_dict())
    missing, unexpected = fused.load_state_dict(plain.state_dict(), strict=False)
    assert not unexpected and missing and all(k.startswith('tracker_fusion.') for k in missing)
    assert fused.tracker_fusion is not fused.fusion
    assert not set(map(id, fused.tracker_fusion.parameters())) & set(map(id, fused.fusion.parameters()))
    feats = features(raw_necks())
    assert plain.attach_tracker_fusion(feats, None) is feats and feats.tracker_fuse is None   # no-op when off


@torch.no_grad()
@pytest.mark.parametrize('share', [False, True])
def test_zero_init_returns_the_unfused_necks(share):
    lift = make(tracker_fusion=True)
    enc = lingbot_encoding(lift)
    for index in (0, 1):
        ref = levels(features(raw_necks(share=share)).tracker_features(index))
        feats = lift.attach_tracker_fusion(features(raw_necks(share=share)), enc)
        got = feats.tracker_features(index)
        for neck, maps in levels(got).items():
            for a, b in zip(maps, ref[neck]):
                assert torch.equal(a, b)
            assert torch.equal(got[neck]['vision_features'], maps[-1])


@torch.no_grad()
def test_fusion_uses_this_images_latents_on_every_level():
    lift = make(tracker_fusion=True)
    lift.tracker_fusion.proj.weight.normal_(0, 0.1)
    enc = lingbot_encoding(lift)
    raw = raw_necks()
    for index in (0, 1):
        got = lift.attach_tracker_fusion(features(raw_necks()), enc).tracker_features(index)
        for neck in ('interactive', 'sam2_backbone_out'):
            src = [x.tensors[index:index + 1] for x in raw[neck]['backbone_fpn']]
            want = lift.tracker_fusion(visual_feats=src, depth_latents=enc.tokens[index:index + 1],
                                       depth_latents_hw=enc.hw)
            maps = [x.tensors for x in got[neck]['backbone_fpn']]
            assert [m.shape[-2:] for m in maps] == [torch.Size(hw) for hw in LEVELS]
            for a, b, s in zip(maps, want, src):
                torch.testing.assert_close(a, b)
                assert not torch.equal(a, s)
            assert torch.equal(got[neck]['vision_features'], maps[-1])
            # pos encodings untouched
            for p, q in zip(got[neck]['vision_pos_enc'], raw[neck]['vision_pos_enc']):
                assert torch.equal(p, q[index:index + 1])
    other = lift.attach_tracker_fusion(features(raw_necks()), lingbot_encoding(lift, seed=7)).tracker_features(0)
    assert not torch.equal(other['interactive']['backbone_fpn'][0].tensors,
                           lift.attach_tracker_fusion(features(raw_necks()), enc).tracker_features(0)
                           ['interactive']['backbone_fpn'][0].tensors)


def test_tracker_loss_trains_the_fusion_not_the_raw_necks_in_place():
    lift = make(tracker_fusion=True).train()
    enc = lingbot_encoding(lift)
    raw = raw_necks()
    before = [x.tensors.clone() for x in raw['interactive']['backbone_fpn']]
    out = lift.attach_tracker_fusion(features(raw), enc).tracker_features(1)
    loss = sum(x.tensors.sum() for neck in ('interactive', 'sam2_backbone_out') for x in out[neck]['backbone_fpn'])
    loss.backward()
    assert lift.tracker_fusion.proj.weight.grad.abs().sum() > 0
    assert lift.fusion.proj.weight.grad is None                       # the detector fusion is a different layer
    for a, b in zip(raw['interactive']['backbone_fpn'], before):     # the shared raw necks are not modified
        assert torch.equal(a.tensors, b)


def test_zero_anchor_reaches_the_fusion():
    lift = make(tracker_fusion=True).train()
    lift.zero_anchor().backward()
    assert all(p.grad is not None for p in lift.tracker_fusion.parameters())


def test_stream_encode_attaches_the_fusion():
    from wilddet3d.unified.s2 import UnifiedStream
    lift = make(tracker_fusion=True)
    with torch.no_grad():
        lift.tracker_fusion.proj.weight.normal_(0, 0.1)
    T = 2
    raw = raw_necks(T)
    feats = features(raw, T)
    model = SimpleNamespace(lift=lift, training=False, generator=torch.Generator().manual_seed(0),
                            vision=SimpleNamespace(encode=lambda images, detector=True: feats))
    stream = UnifiedStream(model)
    images = torch.randn(T, 3, *HW)
    K = torch.tensor([[60., 0, HW[1] / 2], [0, 60., HW[0] / 2], [0, 0, 1]]).expand(T, 3, 3)
    got, enc = stream.encode(images, None, None, K)
    assert got is feats and feats.tracker_fuse is not None
    with torch.no_grad():
        out = feats.tracker_features(1)
        want = lift.fuse_tracker([x.tensors[1:2] for x in raw['sam2_backbone_out']['backbone_fpn']], enc, 1)
    torch.testing.assert_close(out['sam2_backbone_out']['backbone_fpn'][0].tensors, want[0])
    model.lift = make()                                            # switch off: nothing attached
    feats.tracker_fuse = None
    stream.encode(images, None, None, K)
    assert feats.tracker_fuse is None


def test_builder_rejects_tracker_fusion_without_lingbot():
    from wilddet3d.unified.build import build_unified_s1
    with pytest.raises(ValueError, match='tracker_fusion'):
        build_unified_s1(depth_backend='boxer', tracker_fusion=True)
