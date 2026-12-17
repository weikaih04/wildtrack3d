"""Observation input -> current fusion -> memory -> next prediction -> checkpoint."""
from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from test_box_aligned_v3 import make_aligned
from wilddet3d.depth.optional_depth import collate_depth_observations, OptionalDepthFusion
from wilddet3d.tracking.optional_depth_tracker import OptionalDepthBoxTracker
from wilddet3d.tracking.checkpoint import export_model, restore_model, architecture


class TinyFrameBackbone(nn.Module):
    """Replace only expensive image encoding; actual SAM tracking modules follow."""
    def __init__(self):
        super().__init__()
        self.proj = nn.Conv2d(3, 256, 14, stride=14)
    def forward_image(self, images, **kwargs):
        features = self.proj(images.tensors)
        return {'sam2_backbone_out': {
            'backbone_fpn': [SimpleNamespace(tensors=features)],
            'vision_pos_enc': [torch.zeros_like(features)]}}


def model_and_inputs(predict_3d=False):
    torch.manual_seed(19)
    student, _ = make_aligned()
    student.backbone = TinyFrameBackbone().requires_grad_(False)
    model = OptionalDepthBoxTracker(student, depth_dropout=0, predict_3d=predict_3d)
    images = torch.randn(3, 3, 56, 56)
    boxes = torch.tensor([[.2, .2, .6, .6]]).repeat(17, 1)
    depths = [torch.ones(1, 56, 56)*5, None, torch.ones(1, 56, 56)*7]
    return model, images, boxes, depths


def test_mixed_observations_never_fall_back_to_gt():
    images = torch.zeros(3, 3, 4, 4)
    samples = [dict(depth_input=torch.ones(1, 4, 4)*7),
               dict(depth_gt=torch.ones(1, 4, 4)*99, depth_maps=torch.ones(4, 4)*88),
               dict(depth_input=torch.ones(4, 4)*2, depth_input_valid=torch.zeros(4, 4, dtype=torch.bool))]
    d, v = collate_depth_observations(samples, images)
    assert (d[0] == 7).all() and v[0].all()
    assert (d[1:] == 0).all() and not v[1:].any()
    assert collate_depth_observations(samples[1:2], images[1:2]) == (None, None)
    with pytest.raises(ValueError, match='requires'):
        collate_depth_observations([dict(depth_input_valid=torch.ones(4, 4))], images[:1])


def test_clip_streaming_equivalence_and_no_future_frame_or_depth_leakage():
    model, images, boxes, depths = model_and_inputs()
    model.eval()
    with torch.no_grad():
        # Emulate learned depth columns so this tests causality beyond zero-init.
        for layer in model.tracker.memory_attention.layers:
            layer.cross_attn_v_proj.depth_proj.weight.normal_(std=.03)
        full = model(images, boxes, depths=depths)
        prefix = model(images[:2], boxes, depths=depths[:2])
        changed = images.clone(); changed[2] *= 100
        future = model(changed, boxes, depths=[depths[0], None, depths[2]*100])
        state = model.new_state(17, 'cpu')
        for t in range(3):
            one = model.track_step(images[t:t+1], state,
                                   depth=None if depths[t] is None else depths[t].unsqueeze(0),
                                   initial_boxes=boxes if t == 0 else None)
            torch.testing.assert_close(full[t]['boxes'], one['boxes'])
            if t < 2:
                torch.testing.assert_close(full[t]['boxes'], prefix[t]['boxes'])
                torch.testing.assert_close(full[t]['boxes'], future[t]['boxes'])


def test_optimizer_step_strict_archive_and_resume(tmp_path):
    model, images, boxes, depths = model_and_inputs()
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    out = model(images[:2], boxes, depths=depths[:2])[-1]
    loss = (out['boxes']-boxes).abs().mean() + out['object_score_logits'].square().mean()
    loss.backward(); optimizer.step(); optimizer.zero_grad(set_to_none=True)
    assert model.tracker.memory_attention.layers[0].cross_attn_v_proj.depth_proj.weight.abs().sum() > 0
    path = tmp_path / 'depth.pt'
    export_model(model, path, trained=True)
    saved = torch.load(path, weights_only=True)
    assert not any('lingbot' in k or 'geometry_encoder' in k for k in saved['model'])
    clone, _, _, _ = model_and_inputs()
    assert restore_model(clone, path) is True
    opt2 = torch.optim.AdamW(clone.parameters(), lr=1e-4)
    opt2.load_state_dict(optimizer.state_dict())
    model.eval(); clone.eval()
    with torch.no_grad():
        a = model(images, boxes, depths=depths)
        b = clone(images, boxes, depths=depths)
    for x, y in zip(a, b):
        torch.testing.assert_close(x['boxes'], y['boxes'], rtol=0, atol=0)
    saved['architecture']['missing_depth'] = 0
    torch.save(saved, path)
    with pytest.raises(ValueError, match='architecture'):
        restore_model(clone, path)
    saved['format'] = 'sam31_multiplex_box_v3'
    torch.save(saved, path)
    with pytest.raises(ValueError, match='native-query v4'):
        restore_model(clone, path)


def test_full_1008_rectangle_memory_preserves_72_grid():
    student, _ = make_aligned()
    encoder = student.memory_encoder.eval()
    encoder.image_size = 1008
    encoder.box_downsampler.interpol_size = [1152, 1152]
    features = torch.randn(1, 256, 72, 72)
    boxes = torch.tensor([.2, .2, .6, .6]).repeat(1, 16, 1)
    valid = torch.zeros(1, 16); valid[:, :2] = 1
    depth = torch.full((1, 1, 1008, 1008), 12.34567)
    fusion = OptionalDepthFusion(depth_dropout=0).eval()
    with torch.no_grad():
        patch, _ = fusion.prepare(features, depth, image_hw=(1008, 1008))
        fused = fusion.fuse_patch(features, patch, image_hw=(1008, 1008))
        memory, pos = encoder(fused, boxes, valid, valid, valid)
    assert memory.shape == pos.shape == (1, 256, 72, 72)
    assert patch.shape == (1, 1, 72, 72) and patch.dtype == torch.float32
    assert patch.numel()*patch.element_size() == 20736
    torch.testing.assert_close(patch, torch.full_like(patch, 12.34567))


def test_checkpointing_matches_forward_and_gradients():
    model, images, boxes, depths = model_and_inputs()
    other = deepcopy(model)
    model.train(); other.train()
    other.tracker.memory_attention.use_act_checkpoint = True
    torch.manual_seed(52)  # identical dropout masks in both training forwards
    a = model(images[:2], boxes, depths=depths[:2])[-1]
    torch.manual_seed(52)
    b = other(images[:2], boxes, depths=depths[:2])[-1]
    torch.testing.assert_close(a['boxes'], b['boxes'], rtol=0, atol=0)
    (a['boxes'].sum()+a['object_score_logits'].sum()).backward()
    (b['boxes'].sum()+b['object_score_logits'].sum()).backward()
    for (name, p), (other_name, q) in zip(model.named_parameters(), other.named_parameters()):
        assert name == other_name
        if p.grad is not None:
            torch.testing.assert_close(p.grad, q.grad, rtol=1e-5, atol=1e-6)


def test_eval_guard_and_input_resolution():
    model, images, boxes, depths = model_and_inputs()
    state = model.new_state(17, 'cpu')
    model.train()
    with pytest.raises(ValueError, match='eval'):
        model.track_step(images[:1], state, initial_boxes=boxes)
    with pytest.raises(ValueError, match='resolution'):
        model.step(torch.zeros(1, 3, 28, 28), state, initial_boxes=boxes)
    with pytest.raises(ValueError, match='one entry'):
        model(images, boxes, depths=depths[:1])
