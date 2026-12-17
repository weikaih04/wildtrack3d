"""Compare the real six-layer SAM image decoder and WildDet criterion to pinned pre-refactor code.

Only the expensive vision/text feature extraction is substituted. Geometry prompts,
encoder, decoder, matching, 3D head and all image loss paths execute their real code.
The reference is loaded from an immutable repository revision, not a second copy
of the newly extracted helper.
"""
from copy import deepcopy
from pathlib import Path
import subprocess
import sys
import types

import pytest
import torch
from torch import nn

from test_optional_depth_image import batch
from wilddet3d.model import WildDet3D
from wilddet3d.loss.wilddet3d_loss import WildDet3DLoss, WildDet3DLossConfig
from wilddet3d.depth.optional_depth import OptionalDepthFusion

BASELINE = 'baa47fc'
ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def cpu_only_pinned_allocation(monkeypatch):
    # SAM pins a four-element host scale tensor even for a CPU forward.
    # CPU-only CI has no CUDA pin allocator; omitting that allocation does not
    # change any tensor value, model operation or gradient in either reference.
    if not torch.cuda.is_available():
        monkeypatch.setattr(torch.Tensor, 'pin_memory', lambda self, *args, **kwargs: self)


def reference(name, path):
    try:
        source = subprocess.check_output(['git', 'show', f'{BASELINE}:{path}'], cwd=ROOT, text=True,
                                         stderr=subprocess.DEVNULL)
    except (subprocess.CalledProcessError, FileNotFoundError):
        pytest.skip(f'the pre-refactor revision {BASELINE} is not in the history of this checkout')
    module = types.ModuleType(name)
    module.__file__ = str(ROOT / path)
    sys.modules[name] = module
    exec(compile(source, module.__file__, 'exec'), module.__dict__)
    return module


class SmallFeatures(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Conv2d(3, 256, 14, stride=14)
        self.text = nn.Parameter(torch.randn(2, 1, 256))
    def forward_image(self, images):
        f = self.proj(images)
        return {'backbone_fpn': [f], 'vision_pos_enc': [torch.zeros_like(f)]}
    def forward_text(self, texts, device):
        return {'language_features': self.text.expand(-1, len(texts), -1),
                'language_mask': torch.zeros(len(texts), 2, dtype=torch.bool, device=device)}


def actual_detector():
    from sam3.model_builder import (_create_sam3_model, _create_sam3_transformer,
        _create_geometry_encoder, _create_dot_product_scoring)
    return _create_sam3_model(SmallFeatures(), _create_sam3_transformer(),
        _create_geometry_encoder(), None, _create_dot_product_scoring(), None, False)


@pytest.mark.parametrize('amp', [False, True])
@pytest.mark.parametrize('auxiliary', [False, True])
def test_actual_image_decoder_predictions_losses_and_gradients_match_before_refactor(amp, auxiliary):
    torch.manual_seed(321)
    current = WildDet3D(decoder_auxiliary_3d=auxiliary, sam3_model=actual_detector(), optional_depth_fusion=OptionalDepthFusion(depth_dropout=0)).train()
    ref_model = reference('wilddet3d._reference_model', 'wilddet3d/model.py')
    ref_head = reference('wilddet3d.head._reference_head', 'wilddet3d/head/head_3d.py')
    ref_loss = reference('wilddet3d.loss._reference_loss', 'wilddet3d/loss/wilddet3d_loss.py')
    previous = ref_model.WildDet3D(sam3_model=deepcopy(current.sam3),
        bbox3d_head=ref_head.Det3DHead(use_camera_prompt=True, use_depth_prompt=False),
        optional_depth_fusion=deepcopy(current.optional_depth_fusion)).train()
    previous.load_state_dict(current.state_dict(), strict=True)
    sample = batch()
    sample.depth_input = torch.ones(1, 1, 56, 56)*7
    sample.gt_boxes3d = torch.tensor([[[0., 0., 6., 2., 4., 3., 1., 0., 0., 0.]]])
    criteria = [WildDet3DLoss(WildDet3DLossConfig(use_o2m=True, use_3d_conf=True)),
                ref_loss.WildDet3DLoss(ref_loss.WildDet3DLossConfig(use_o2m=True, use_3d_conf=True))]
    outputs, losses = [], []
    for model, criterion in zip((current, previous), criteria):
        torch.manual_seed(777)
        with torch.autocast('cpu', dtype=torch.bfloat16, enabled=amp):
            out = model(sample)
            loss = criterion(out, sample)
        outputs.append(out); losses.append(loss)
        sum(loss.values()).backward()
    assert len(outputs[0].aux_outputs or []) == len(outputs[1].aux_outputs or []) == (5 if auxiliary else 0)
    for field in outputs[0]._fields:
        a, b = getattr(outputs[0], field), getattr(outputs[1], field)
        if isinstance(a, torch.Tensor):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
    for a, b in zip(outputs[0].aux_outputs or [], outputs[1].aux_outputs or []):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    torch.testing.assert_close(losses[0], losses[1], rtol=2e-6, atol=2e-6)
    assert any(k.startswith('d4.') for k in losses[0]) == auxiliary
    for (name, a), (other, b) in zip(current.named_parameters(), previous.named_parameters()):
        assert name == other
        assert (a.grad is None) == (b.grad is None), name
        if a.grad is not None:
            torch.testing.assert_close(a.grad, b.grad, rtol=2e-5, atol=2e-6, msg=name)
    for i in range(6 if auxiliary else 1):
        assert current.bbox3d_head.reg_branches[i][-1].weight.grad.abs().sum() > 0


def test_real_image_and_video_alternate_through_one_task_router():
    from test_video_shared_gradient import fixture
    from wilddet3d.training.task_router import WildTrackTaskRouter, configure_training_phase
    from wilddet3d.training.task_loss import TaskLossAdapter
    torch.manual_seed(41)
    old_router, video_criterion, vin, vb, *_ = fixture()
    image = WildDet3D(sam3_model=actual_detector(), decoder_auxiliary_3d=True,
        optional_depth_fusion=OptionalDepthFusion(depth_dropout=0)).train()
    model = configure_training_phase(WildTrackTaskRouter(old_router.video_model, image), 'head').train()
    from vis4d.engine.loss_module import LossModule
    from wilddet3d.connector import WildDet3DLossConnector
    # Use the same Vis4D wrapper/connector as the production image config.
    image_loss = LossModule(losses=[dict(
        loss=WildDet3DLoss(WildDet3DLossConfig(use_o2m=True, use_3d_conf=True)),
        connector=WildDet3DLossConnector())], exclude_attributes=[
            'WildDet3DLoss.metric_ce_f1', 'WildDet3DLoss.metric_presence_acc',
            'WildDet3DLoss.metric_fusion_delta'])
    criterion = TaskLossAdapter(video_loss=video_criterion.video_loss, image_loss=image_loss)
    sample = batch()
    sample.gt_boxes3d = torch.tensor([[[0., 0., 6., 2., 4., 3., 1., 0., 0., 0.]]])
    optimizer = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=1e-5)
    for task in ('image_detection', 'video_3d'):
        optimizer.zero_grad(set_to_none=True)
        active, inactive = ((image.bbox3d_head, model.video_head) if task == 'image_detection'
                            else (model.video_head, image.bbox3d_head))
        snapshot = {n: p.detach().clone() for n, p in inactive.named_parameters()}
        if task == 'image_detection':
            output = model(task, image_inputs={'batch': sample})
            total, _ = criterion(output, {'task': task, 'image_batch': sample})
            assert len(output['image_output'].aux_outputs) == 5
        else:
            total, _ = criterion(model(task, inputs=[vin]), vb)
        total.backward()
        assert all(p.grad is None for p in inactive.parameters())
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in active.reg_branches.parameters())
        optimizer.step()
        for n, p in inactive.named_parameters():
            torch.testing.assert_close(p, snapshot[n], rtol=0, atol=0)


def test_3d_term_weights_scale_one_to_one_and_one_to_many_losses_once():
    """loss_<3d term>_weight multiplies the o2o, o2m and auxiliary terms exactly once
    (upstream WildDet3D squared it on the o2m path; identical at its weights of 1)."""
    torch.manual_seed(321)
    model = WildDet3D(decoder_auxiliary_3d=True, sam3_model=actual_detector(),
                      optional_depth_fusion=OptionalDepthFusion(depth_dropout=0)).train()
    sample = batch()
    sample.depth_input = torch.ones(1, 1, 56, 56) * 7
    sample.gt_boxes3d = torch.tensor([[[0., 0., 6., 2., 4., 3., 1., 0., 0., 0.]]])
    torch.manual_seed(777)
    with torch.no_grad():
        out = model(sample)
    # No o2m clipping: an untrained model's o2m terms can exceed the 150 clip once scaled.
    base = WildDet3DLoss(WildDet3DLossConfig(use_o2m=True, use_3d_conf=True, o2m_loss_clip=1e9))(out, sample)
    weights = dict(loss_delta_2d_weight=2.0, loss_depth_weight=5.0, loss_dim_weight=3.0, loss_rot_weight=0.5)
    scaled = WildDet3DLoss(WildDet3DLossConfig(use_o2m=True, use_3d_conf=True, o2m_loss_clip=1e9, **weights))(
        out, sample)
    for key, value in base.items():
        term = key.split('.')[-1].removeprefix('o2m_')
        factor = weights.get(term + '_weight', 1.0)
        if term in ('loss_depth', 'loss_dim', 'loss_rot'):
            assert float(value) > 0, key
        torch.testing.assert_close(scaled[key], value * factor, rtol=1e-5, atol=1e-7, msg=key)
