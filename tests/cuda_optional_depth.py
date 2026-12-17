"""Explicit H200 inference checks: run separately in a Slurm GPU step."""
from copy import deepcopy

import pytest
import torch

from test_box_aligned_v3 import make_aligned
from wilddet3d.tracking.optional_depth_tracker import OptionalDepthBoxTracker


@pytest.fixture(autouse=True)
def explicit_fp32_precision():
    # SAM's model_builder enables TF32 globally on import. An FP32 oracle must
    # disable that; BF16 is tested separately via explicit autocast below.
    matmul = torch.backends.cuda.matmul.allow_tf32
    cudnn = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    yield
    torch.backends.cuda.matmul.allow_tf32 = matmul
    torch.backends.cudnn.allow_tf32 = cudnn


@pytest.mark.parametrize('amp', [False, True])
@pytest.mark.parametrize('predict_3d', [False, True])
def test_cuda_original_parity_and_missing_depth(amp, predict_3d):
    assert torch.cuda.is_available(), 'this suite requires an allocated CUDA device'
    torch.manual_seed(29)
    student, _ = make_aligned()
    baseline = deepcopy(student).cuda().eval()
    model = OptionalDepthBoxTracker(student, depth_dropout=0, predict_3d=predict_3d).cuda().eval()
    dtype = torch.bfloat16 if amp else torch.float32
    frames = torch.randn(3, 256, 4, 4, device='cuda', dtype=dtype)
    boxes = torch.tensor([[.2, .2, .6, .6]], device='cuda').repeat(17, 1)
    k = torch.tensor([[[40., 0., 28.], [0., 40., 28.], [0., 0., 1.]]], device='cuda')
    state = model.new_state(17, 'cuda'); original = baseline.new_state(17, 'cuda')
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16, enabled=amp):
        for t in range(3):
            initial = boxes if t == 0 else None
            result = model.step_features(frames[t:t+1], frames[t:t+1], state,
                image_hw=(56, 56), intrinsics=k, initial_boxes=initial,
                depth=torch.full((1, 1, 56, 56), 12.34567, device='cuda') if t == 0 else None)
            expected = baseline.step_features(frames[t:t+1], frames[t:t+1], original, initial_boxes=initial)
            torch.testing.assert_close(result['boxes'], expected['boxes'], rtol=2e-3 if amp else 1e-5,
                                       atol=2e-3 if amp else 2e-6)
            assert state.entries[-1]['depth'].dtype == torch.float32
            if predict_3d:
                assert result['boxes3d'].shape == (17, 10) and torch.isfinite(result['boxes3d']).all()
    torch.cuda.synchronize()


def test_cuda_1008_grid_multiobject_history():
    assert torch.cuda.is_available()
    student, _ = make_aligned()
    student.image_size = student.memory_encoder.image_size = 1008
    student.memory_encoder.box_downsampler.interpol_size = [1152, 1152]
    model = OptionalDepthBoxTracker(student, depth_dropout=0, predict_3d=False).cuda().eval()
    frames = torch.randn(2, 256, 72, 72, device='cuda', dtype=torch.bfloat16)
    boxes = torch.tensor([[.2, .2, .6, .6]], device='cuda').repeat(17, 1)
    state = model.new_state(17, 'cuda')
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
        for t in range(2):
            result = model.step_features(frames[t:t+1], frames[t:t+1], state,
                image_hw=(1008, 1008), initial_boxes=boxes if t == 0 else None,
                depth=torch.full((1, 1, 1008, 1008), 7., device='cuda') if t == 0 else None)
            assert result['memory'].shape == (2, 256, 72, 72)
            assert state.entries[-1]['depth'].shape == (1, 1, 72, 72)
            assert torch.isfinite(result['boxes']).all()
    assert (state.entries[0]['depth'] == 7).all()
    assert (state.entries[1]['depth'] == -1).all()
    torch.cuda.synchronize()


def test_cuda_default_tf32_roundoff_is_bounded():
    # The official import enables TF32. Test that production precision too,
    # separately from the strict FP32 oracle above; do not label it exact FP32.
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(29)
    student, _ = make_aligned()
    baseline = deepcopy(student).cuda().eval()
    model = OptionalDepthBoxTracker(student, depth_dropout=0, predict_3d=False).cuda().eval()
    frames = torch.randn(3, 256, 4, 4, device='cuda')
    boxes = torch.tensor([[.2, .2, .6, .6]], device='cuda').repeat(17, 1)
    state = model.new_state(17, 'cuda'); original = baseline.new_state(17, 'cuda')
    with torch.no_grad():
        for t in range(3):
            initial = boxes if t == 0 else None
            actual = model.step_features(frames[t:t+1], frames[t:t+1], state,
                image_hw=(56, 56), initial_boxes=initial)
            expected = baseline.step_features(frames[t:t+1], frames[t:t+1], original, initial_boxes=initial)
            assert (actual['boxes']-expected['boxes']).abs().max() < 1e-3


def test_cuda_1008_auxiliary_3d_multibucket_backward():
    """Real tracker/head at production feature resolution, crossing 16-slot buckets."""
    assert torch.cuda.is_available()
    student, _ = make_aligned()
    student.image_size = student.memory_encoder.image_size = 1008
    student.memory_encoder.box_downsampler.interpol_size = [1152, 1152]
    model = OptionalDepthBoxTracker(student, depth_dropout=0).cuda().train()
    features = torch.randn(2, 256, 72, 72, device='cuda', requires_grad=True)
    boxes = torch.tensor([[.2, .2, .6, .6]], device='cuda').repeat(17, 1)
    k = torch.tensor([[[700., 0., 504.], [0., 700., 504.], [0., 0., 1.]]], device='cuda')
    state = model.new_state(17, 'cuda')
    with torch.autocast('cuda', dtype=torch.bfloat16):
        first = model.step_features(features[:1], features[:1], state, image_hw=(1008, 1008),
            initial_boxes=boxes, intrinsics=k, depth=torch.full((1, 1, 1008, 1008), 7., device='cuda'))
        first['memory'].retain_grad()
        second = model.step_features(features[1:], features[1:], state, image_hw=(1008, 1008), intrinsics=k)
        stages = second['aux_outputs'] + [second]
        assert len(stages) == 2
        total = sum(s['regression3d'].float().square().mean() + s['quality3d_logits'].float().square().mean()
                    + s['boxes2d'].float().square().mean() for s in stages)
    total.backward()
    assert first['memory'].grad is not None and first['memory'].grad.abs().sum() > 0
    for branches in (model.bbox3d_head.reg_branches, model.bbox3d_head.conf_branches,
                     model.bbox3d_head.project_rays, model.bbox3d_head.prompt_camera):
        for branch in branches:
            grads = [p.grad for p in branch.parameters() if p.grad is not None]
            assert grads and all(torch.isfinite(g).all() for g in grads)
            assert sum(g.abs().sum() for g in grads) > 0
    assert state.entries[0]['depth'].shape == (1, 1, 72, 72)
    assert state.entries[0]['depth'].dtype == torch.float32
    torch.cuda.synchronize()
