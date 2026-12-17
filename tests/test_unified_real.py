"""Unified S1 model against the real SAM3.1 weights (GPU; set WILDTRACK_REAL_CKPT=1).

1. One shared tri-neck pass gives the stand-alone SAM3.1 detector exactly its own
   backbone features and grounding outputs.
2. The tracker prompt-frame features replayed from that pass equal the tracker's
   own per-frame backbone call.
"""
import os

import numpy as np
import pytest
import torch
from PIL import Image

from wilddet3d.paths import ws

DEVICE = os.environ.get('WILDTRACK_TEST_DEVICE', 'cuda')
pytestmark = pytest.mark.skipif(os.environ.get('WILDTRACK_REAL_CKPT') != '1'
                                or (DEVICE == 'cuda' and not torch.cuda.is_available()),
                                reason='real-checkpoint test (WILDTRACK_REAL_CKPT=1, WILDTRACK_TEST_DEVICE)')
if DEVICE == 'cpu':
    torch.Tensor.pin_memory = lambda self, *args, **kwargs: self   # SAM3 pins a constant; CPU-only test host
IMAGES = [ws('data/wilddet3d_hf/in_the_wild/images/coco_test/000000000001.jpg'),
          ws('data/wilddet3d_hf/in_the_wild/images/coco_test/000000000016.jpg')]


def centerpad(path, size=1008):
    image = Image.open(path).convert('RGB')
    w, h = image.size
    s = size / max(w, h)
    rw, rh = round(w * s), round(h * s)
    rgb = torch.from_numpy(np.asarray(image.resize((rw, rh), Image.BILINEAR))).permute(2, 0, 1).float() / 255
    rgb = (rgb - .5) / .5
    fill = torch.tensor([2 * x - 1 for x in (.485, .456, .406)])[:, None, None]
    left, top = (size - rw) // 2, (size - rh) // 2
    return torch.nn.functional.pad(rgb - fill, (left, size - rw - left, top, size - rh - top)) + fill


@pytest.fixture(scope='module')
def models():
    from wilddet3d.unified.build import build_tracker, build_detector
    from wilddet3d.unified.shared_vision import SharedVision
    tracker = build_tracker().to(DEVICE).eval()
    reference = build_detector(keep_vision=True).to(DEVICE).eval()
    shared = build_detector().to(DEVICE).eval()
    return tracker, reference, shared, SharedVision(tracker)


@pytest.fixture(scope='module')
def images():
    return torch.stack([centerpad(p) for p in IMAGES]).to(DEVICE)


@torch.no_grad()
def test_detector_features_and_grounding_match_standalone(models, images):
    from sam3.model.data_misc import FindStage
    tracker, reference, shared, vision = models
    ref = reference.backbone.forward_image(images)
    got = vision.encode(images).detector
    assert len(got['backbone_fpn']) == len(ref['backbone_fpn']) == 3
    for a, b in zip(got['backbone_fpn'] + got['vision_pos_enc'], ref['backbone_fpn'] + ref['vision_pos_enc']):
        assert torch.equal(a, b)
    text = ['person', 'dog']
    outs = []
    for model, backbone_out in ((reference, ref), (shared, got)):
        backbone_out = dict(backbone_out, img_batch_all_stages=images)
        backbone_out.update(model.backbone.forward_text(text, device=images.device))
        find = FindStage(img_ids=torch.tensor([0, 1], device=DEVICE), text_ids=torch.tensor([0, 1], device=DEVICE),
                         input_boxes=torch.zeros(0, 2, 4, device=DEVICE),
                         input_boxes_mask=torch.zeros(2, 0, dtype=torch.bool, device=DEVICE),
                         input_boxes_label=torch.zeros(0, 2, dtype=torch.long, device=DEVICE),
                         input_points=torch.zeros(0, 2, 2, device=DEVICE),
                         input_points_mask=torch.zeros(2, 0, dtype=torch.bool, device=DEVICE), object_ids=None)
        outs.append(model.forward_grounding(backbone_out=backbone_out, find_input=find, find_target=None,
                                            geometric_prompt=model._get_dummy_prompt(num_prompts=2)))
    for key in ('pred_logits', 'pred_boxes', 'queries', 'presence_logit_dec'):
        assert torch.equal(outs[0][key], outs[1][key]), key


@torch.no_grad()
def test_tracker_prompt_features_match_native_call(models, images):
    from sam3.model.data_misc import NestedTensor
    tracker, _, _, vision = models
    replay = vision.encode(images).tracker_features(1)
    _, native = tracker._prepare_backbone_features_per_frame(
        NestedTensor(images, None), torch.ones(1, dtype=torch.long, device=DEVICE),
        need_interactive_out=True, need_propagation_out=True)
    assert replay.keys() == native.keys()
    for neck in native:
        for field in ('vision_feats', 'vision_pos_embeds'):
            for a, b in zip(replay[neck][field], native[neck][field]):
                if DEVICE == 'cpu':
                    assert torch.equal(a, b), (neck, field)
                else:
                    # The shared pass runs the ViT on the whole batch, the native call on one
                    # image; GPU kernels differ by batch size (bitwise equal on CPU).
                    err = (a - b).abs().max().item() / b.abs().max().item()
                    print(neck, field, 'max rel err', err)
                    assert err < 1e-3, (neck, field, err)
        assert replay[neck]['feat_sizes'] == native[neck]['feat_sizes']


@torch.no_grad()
def test_trunk_is_vit_output(models, images):
    tracker, _, _, vision = models
    features = vision.encode(images)
    assert features.trunk.shape == (2, 1024, 72, 72)
    assert torch.equal(features.trunk, vision.trunk(images)[-1])


def test_each_parameter_registered_once_and_vis4d_groups_disjoint():
    from vis4d.engine.optim.optimizer import add_params
    from wilddet3d.unified.build import build_unified_s1
    model = build_unified_s1()
    named = list(model.named_parameters(remove_duplicate=False))
    assert len(named) == len({id(p) for _, p in named})
    params = [{'params': [], 'lr': 1}, {'params': []}]
    add_params(params, model, [{'custom_keys': ['track.tracker.'], 'lr_mult': 0.1}])
    ids = [id(p) for g in params for p in g['params']]
    assert len(ids) == len(set(ids)) == len(named)
    assert any(n.startswith('track.tracker.backbone.vision_backbone.trunk.blocks.31') for n, _ in named)
    assert model.vision.tracker is model.track.tracker and model.bbox3d_head is model.lift.head
