"""Whole-model step-0 checks of depth_backend='lingbot' against the Boxer model, both from one S2 checkpoint
(WILDTRACK_REAL_CKPT=1; WILDTRACK_TEST_DEVICE=cpu by default; minutes on CPU).

With the zero-initialised early fusion the lingbot model is the same SAM3.1 detector and tracker as the
checkpoint: identical 2D grounding and identical tracker masks / presence on a clip. Only the 3D readout
(LingBot + WildDet3D head branch 0) differs; it must produce finite boxes and write the 3D memory.
"""
import os
from types import SimpleNamespace

import pytest
import torch

from wilddet3d.paths import ws
from test_unified_real import IMAGES, centerpad

DEVICE = os.environ.get('WILDTRACK_TEST_DEVICE', 'cpu')
INIT = os.environ.get('WILDTRACK_LINGBOT_INIT') or ws('outputs/unified_s2/runs/'
                                                           's2_mem3d_points/2026-10-14_00-21-30/checkpoints/epochs/epoch=0-step=389.ckpt')
pytestmark = pytest.mark.skipif(os.environ.get('WILDTRACK_REAL_CKPT') != '1' or not os.path.exists(INIT)
                                or (DEVICE == 'cuda' and not torch.cuda.is_available()),
                                reason='real-checkpoint test (WILDTRACK_REAL_CKPT=1)')
if DEVICE == 'cpu':
    torch.Tensor.pin_memory = lambda self, *args, **kwargs: self


@pytest.fixture(scope='module')
def models():
    from wilddet3d.unified.build import build_unified_s1
    torch.set_num_threads(int(os.environ.get('WILDTRACK_TEST_THREADS', 16)))
    boxer = build_unified_s1(init_checkpoint=INIT, memory3d='points', depth_tokens=True,   # M2: pathways A/B
                             depth_query=True).to(DEVICE).eval()
    lingbot = build_unified_s1(init_checkpoint=INIT, memory3d='points', depth_backend='lingbot').to(DEVICE).eval()
    return boxer, lingbot


def _padding(path, size=1008):
    from PIL import Image
    w, h = Image.open(path).size
    s = size / max(w, h)
    rw, rh = round(w * s), round(h * s)
    left, top = (size - rw) // 2, (size - rh) // 2
    return [left, size - rw - left, top, size - rh - top]


def test_shared_weights_and_trainable(models):
    boxer, lingbot = models
    a, b = boxer.state_dict(), lingbot.state_dict()
    shared = [k for k in a if not k.startswith('lift.')]
    assert shared and all(k in b and torch.equal(a[k], b[k]) for k in shared)
    assert not [k for k in b if not k.startswith('lift.') and k not in a]
    from wilddet3d.unified.s2 import configure_s2_trainable
    configure_s2_trainable(lingbot)
    trainable = {n for n, p in lingbot.named_parameters() if p.requires_grad}
    assert not [n for n in trainable if n.startswith('lift.backend.')]
    for prefix in ('lift.fusion.', 'lift.head.', 'lift.token2emb.', 'lift.mem3d.'):
        assert any(n.startswith(prefix) for n in trainable), prefix
    lingbot.eval()


@torch.no_grad()
def test_step0_grounding_equals_checkpoint(models):
    from wilddet3d.unified.lingbot_lift import sam_to_imagenet
    boxer, lingbot = models
    images_sam = centerpad(IMAGES[0])[None].to(DEVICE)
    batch = SimpleNamespace(images=sam_to_imagenet(images_sam), intrinsics=torch.tensor(
        [[[800., 0, 504], [0, 800., 504], [0, 0, 1]]], device=DEVICE), padding=[_padding(IMAGES[0])],
        img_ids=torch.tensor([0], device=DEVICE), text_ids=torch.tensor([0], device=DEVICE), unique_texts=['person'],
        geo_boxes=None, geo_boxes_mask=None, geo_box_labels=None, geo_points=None, geo_points_mask=None)
    features = lingbot.vision.encode(images_sam)
    text = lingbot.sam3.backbone.forward_text(batch.unique_texts, device=DEVICE)
    enc, got, reg, conf = lingbot._ground_lingbot(batch, features, text, None)
    ref_features = boxer.vision.encode(images_sam)
    backbone_out = dict(ref_features.detector, img_batch_all_stages=batch.images)
    backbone_out.update(boxer.sam3.backbone.forward_text(batch.unique_texts, device=DEVICE))
    ref = boxer.sam3.forward_grounding(backbone_out=backbone_out, find_input=boxer._build_find_stage(batch, DEVICE),
                                       find_target=None, geometric_prompt=boxer._build_geometric_prompt(batch, DEVICE))
    for key in ('pred_logits', 'pred_boxes', 'queries'):
        assert torch.equal(got[key], ref[key]), key
    assert reg.shape[:2] == got['queries'].shape[:2] and torch.isfinite(reg).all() and torch.isfinite(conf).all()
    assert enc.tokens.shape[1] == enc.hw[0] * enc.hw[1] and float(enc.depth.max()) > 0


@torch.no_grad()
def test_step0_tracking_clip(models):
    from wilddet3d.unified.s2 import UnifiedStream
    boxer, lingbot = models
    T = 3
    image = centerpad(IMAGES[0]).to(DEVICE)
    images = torch.stack([torch.roll(image, shifts=4 * t, dims=-1) for t in range(T)])
    pad = _padding(IMAGES[0])
    g = torch.Generator().manual_seed(0)
    depth = (torch.rand(T, 1, 72, 72, generator=g) * 3 + 1).to(DEVICE)
    clip = dict(images=images, intrinsics=torch.tensor([[800., 0, 504], [0, 800., 504], [0, 0, 1]], device=DEVICE).expand(T, 3, 3),
                initial_boxes=torch.tensor([[0.30, 0.35, 0.55, 0.80]], device=DEVICE),
                depth_patches=depth, depth_coverage=torch.ones_like(depth), preprocessing={'padding': pad})
    outs = {name: UnifiedStream(m).clip(clip) for name, m in (('boxer', boxer), ('lingbot', lingbot))}
    for t in range(T):
        a, b = outs['boxer'][t], outs['lingbot'][t]
        assert torch.equal(a['mask_logits'], b['mask_logits']), t
        assert torch.equal(a['object_score_logits'], b['object_score_logits']), t
        assert b['boxes3d'].shape == (1, 10) and torch.isfinite(b['boxes3d']).all(), t
        assert torch.isfinite(b['regression3d']).all() and torch.isfinite(b['quality3d_logits']).all()
