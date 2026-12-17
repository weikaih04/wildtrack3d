"""Image training/inference plumbing, with a controlled detector feature source."""
import sys
from copy import deepcopy

import pytest
import torch
from torch import nn

from wilddet3d.depth.optional_depth import OptionalDepthFusion
from wilddet3d.data_types import WildDet3DInput
from wilddet3d.model import WildDet3D


class FeatureBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Conv2d(3, 256, 14, stride=14)
    def forward_image(self, images):
        return {'backbone_fpn': [self.proj(images)]}
    def forward_text(self, texts, device):
        return {}


class ControlledDetector(nn.Module):
    """Only SAM detector execution is substituted; real WildDet/head/coder run."""
    def __init__(self):
        super().__init__()
        self.hidden_dim = 256
        self.matcher = object()
        self.backbone = FeatureBackbone()
        self.seen_feature = None
    def forward_grounding(self, backbone_out, find_input, find_target, geometric_prompt):
        f = backbone_out['backbone_fpn'][-1]
        self.seen_feature = f
        q = f.mean((-1, -2))[find_input.img_ids].unsqueeze(1)
        boxes = q.new_tensor([.2, .2, .6, .6]).expand(len(q), 1, 4)
        return dict(pred_logits=q[..., :1], queries=q, pred_boxes_xyxy=boxes,
                    pred_boxes=q.new_tensor([.4, .4, .4, .4]).expand_as(boxes), indices=None)


def batch():
    return WildDet3DInput(images=torch.randn(1, 3, 56, 56),
        intrinsics=torch.tensor([[[40., 0., 28.], [0., 40., 28.], [0., 0., 1.]]]),
        img_ids=torch.tensor([0]), text_ids=torch.tensor([0]), unique_texts=['chair'],
        gt_boxes2d=torch.tensor([[[.2, .2, .6, .6]]]), num_gts=torch.tensor([1]))


def test_image_path_uses_explicit_depth_instead_of_lingbot_or_gt(monkeypatch):
    # other test modules may have imported the LingBot backend already: drop it, then check this path does not load it
    monkeypatch.delitem(sys.modules, 'wilddet3d.depth.lingbot_backend', raising=False)
    torch.manual_seed(6)
    detector = ControlledDetector()
    fusion = OptionalDepthFusion(depth_dropout=0)
    model = WildDet3D(sam3_model=detector, optional_depth_fusion=fusion).train()
    assert model.geometry_backend is None and model.early_depth_fusion is None
    assert not model.bbox3d_head.use_depth_prompt
    assert model.bbox3d_head.use_camera_prompt
    sample = batch()
    with torch.no_grad():
        fusion.depth_proj.weight.fill_(.01)
    a = model(sample)
    feature_none = detector.seen_feature.detach().clone()
    sample.depth_gt = torch.full((1, 1, 56, 56), 99.)
    b = model(sample)
    torch.testing.assert_close(feature_none, detector.seen_feature)
    sample.depth_input = torch.full((1, 1, 56, 56), 8.)
    c = model(sample)
    torch.testing.assert_close(detector.seen_feature-feature_none, torch.full_like(feature_none, .01 * torch.log1p(torch.tensor(8.))))
    assert c.pred_boxes_3d.shape == (1, 1, 12)
    c.pred_boxes_3d.square().mean().backward()
    assert fusion.depth_proj.weight.grad.abs().sum() > 0
    assert 'wilddet3d.depth.lingbot_backend' not in sys.modules


def test_model_config_selects_no_backbone_depth_and_preserves_camera_branch():
    from configs.base.model import get_wilddet3d_cfg, get_wilddet3d_hyperparams_cfg
    cfg, _ = get_wilddet3d_cfg(get_wilddet3d_hyperparams_cfg(), geometry_backend_type='optional_depth')
    values = cfg.init_args
    assert values.geometry_backend is None and values.early_depth_fusion is None
    assert values.optional_depth_fusion.init_args.with_rays is False
    assert values.optional_depth_fusion.init_args.visual_dim == 256
    assert not values.use_predicted_intrinsics


def test_optional_model_rejects_old_geometry_combinations():
    with pytest.raises(ValueError, match='replaces'):
        WildDet3D(sam3_model=ControlledDetector(), optional_depth_fusion=OptionalDepthFusion(),
                  geometry_backend=nn.Identity())
    with pytest.raises(ValueError, match='intrinsics'):
        WildDet3D(sam3_model=ControlledDetector(), optional_depth_fusion=OptionalDepthFusion(),
                  use_predicted_intrinsics=True)


def test_predictor_input_api_and_strict_optional_checkpoint(tmp_path):
    from wilddet3d.inference import build_optional_depth_model
    predictor = build_optional_depth_model(sam3_model=ControlledDetector(), device='cpu',
                                           score_threshold=0, score_3d_threshold=0)
    sample = batch()
    args = dict(images=sample.images, intrinsics=sample.intrinsics,
                input_hw=[(56, 56)], original_hw=[(56, 56)], padding=[(0, 0, 0, 0)],
                input_boxes=[[11.2, 11.2, 33.6, 33.6]])
    predictor(**args, depth_input=torch.ones(1, 1, 56, 56)*5)
    with pytest.raises(ValueError, match='use depth_input'):
        predictor(**args, depth_gt=torch.ones(1, 1, 56, 56)*5)
    path = tmp_path/'image.pt'
    torch.save(predictor.wilddet3d.state_dict(), path)
    clone = build_optional_depth_model(path, sam3_model=ControlledDetector(), device='cpu')
    for key, value in predictor.wilddet3d.state_dict().items():
        torch.testing.assert_close(value, clone.wilddet3d.state_dict()[key])
    torch.save({'geometry_backend.fake': torch.ones(1)}, path)
    with pytest.raises(RuntimeError):
        build_optional_depth_model(path, sam3_model=ControlledDetector(), device='cpu')


def test_preprocess_depth_resize_padding_and_intrinsics():
    import numpy as np
    from wilddet3d.preprocessing import preprocess
    image = np.zeros((28, 56, 3), dtype=np.uint8)
    k = np.array([[40., 0., 28.], [0., 40., 14.], [0., 0., 1.]], dtype=np.float32)
    data = preprocess(image, k, depth=np.full((28, 56), 7., dtype=np.float32))
    d, valid = data['depth_input'], data['depth_input_valid']
    assert d.shape == valid.shape == (1, 1, 1008, 1008)
    assert not valid[..., :252, :].any() and not valid[..., 756:, :].any()
    assert valid[..., 252:756, :].all()
    assert (d[valid] == 7).all()
    torch.testing.assert_close(data['intrinsics'][..., :2, 2], torch.tensor([504., 504.]))
    assert d.data_ptr() != data['depth_gt'].data_ptr()


def test_actual_collator_keeps_depth_per_image_not_per_prompt():
    from wilddet3d.connector import WildDet3DCollator
    samples = []
    for i in range(2):
        samples.append(dict(images=torch.zeros(3, 56, 56), intrinsics=torch.eye(3),
            boxes2d=torch.tensor([[5., 5., 20., 20.], [22., 22., 40., 40.]]),
            boxes2d_classes=torch.tensor([0, 1]), boxes2d_names=['chair', 'table']))
    samples[0]['depth_input'] = torch.ones(56, 56)*8
    samples[1]['depth_maps'] = torch.ones(56, 56)*99
    result = WildDet3DCollator(text_query_prob=1.)(samples)
    assert result.depth_input.shape == (2, 1, 56, 56)
    assert (result.depth_input[0] == 8).all()
    assert not result.depth_input_valid[1].any()
    assert len(result.img_ids) == 4  # two categories per image, but only two depth maps


def test_image_training_bf16_has_finite_depth_gradients():
    detector = ControlledDetector()
    fusion = OptionalDepthFusion(depth_dropout=0)
    model = WildDet3D(sam3_model=detector, optional_depth_fusion=fusion).train()
    sample = batch()
    sample.depth_input = torch.ones(1, 1, 56, 56)*7
    with torch.autocast('cpu', dtype=torch.bfloat16):
        result = model(sample)
        loss = result.pred_boxes_3d.square().mean()
    assert torch.isfinite(loss)
    loss.backward()
    assert torch.isfinite(fusion.depth_proj.weight.grad).all()
    assert fusion.depth_proj.weight.grad.abs().sum() > 0
