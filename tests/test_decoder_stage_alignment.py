"""Native decoder auxiliary supervision must not alter propagation semantics."""
from copy import deepcopy

import pytest
import torch

from test_box_aligned_v3 import make_aligned
from test_optional_depth_tracker import inputs, run
from test_video_shared_gradient import fixture
from wilddet3d.tracking.optional_depth_tracker import OptionalDepthBoxTracker
from wilddet3d.loss.video_3d_loss import Video3DLoss


@pytest.mark.parametrize('objects', [1, 17])
@pytest.mark.parametrize('amp', [False, True])
def test_auxiliary_stages_preserve_final_prediction_and_memory(objects, amp):
    torch.manual_seed(102)
    student, _ = make_aligned()
    a = OptionalDepthBoxTracker(student, depth_dropout=0, auxiliary_outputs=True).train()
    b = deepcopy(a)
    b.auxiliary_outputs = False
    f, boxes, k = inputs(objects)
    sa = a.new_state(objects, 'cpu'); sb = deepcopy(sa)
    with torch.no_grad(), torch.autocast('cpu', dtype=torch.bfloat16, enabled=amp):
        for t in range(3):
            torch.manual_seed(200+t)
            x = run(a, f[t:t+1], sa, boxes if t == 0 else None, k=k)
            torch.manual_seed(200+t)
            y = run(b, f[t:t+1], sb, boxes if t == 0 else None, k=k)
            assert len(x['aux_outputs']) == a.num_decoder_layers - 1 == 1
            assert not y.get('aux_outputs')
            for key in ('queries', 'boxes2d', 'object_score_logits', 'regression3d', 'boxes3d', 'memory', 'obj_ptr'):
                torch.testing.assert_close(x[key], y[key], rtol=0, atol=0)
            for ea, eb in zip(sa.entries, sb.entries):
                for key in ea:
                    if isinstance(ea[key], torch.Tensor):
                        torch.testing.assert_close(ea[key], eb[key], rtol=0, atol=0)
    # Evaluation uses the final layer's 3D branch, not branch zero.
    a.eval(); b.eval()
    with torch.no_grad():
        sa = a.new_state(objects, 'cpu')
        out = run(a, f[:1], sa, boxes, k=k)
        rays = a.bbox3d_head.get_camera_embeddings(k, (56, 56), a.ray_downsample)
        expected, _ = a.bbox3d_head.single_forward(a.num_decoder_layers-1, out['queries'][:, None], rays.expand(objects, -1, -1), None)
        torch.testing.assert_close(out['regression3d'], expected[:, 0])


def test_auxiliary_loss_equals_explicit_stage_sum_and_keeps_counts_unweighted():
    router, _, vin, vb, *_ = fixture()
    output = router('video_3d', inputs=[vin])
    criterion = Video3DLoss(auxiliary_layers=1, auxiliary_weight=.3, anchor_gt_probability=1)
    total, metrics = criterion(output, vb)
    plain = Video3DLoss(anchor_gt_probability=1)
    final, fm = plain(output, vb)
    aux, am = plain(dict(output, clips=[[f['aux_outputs'][0] for f in output['clips'][0]]]), vb)
    torch.testing.assert_close(total, final+.3*aux)
    for key in am:
        if key.startswith(('object_frames/', 'contributing_clips/', 'normalizer/')):
            torch.testing.assert_close(metrics['d0.'+key], am[key])
    total.backward()
    for stage in router.video_head.reg_branches:
        assert stage[-1].weight.grad.abs().sum() > 0
    with pytest.raises(ValueError, match='auxiliary stages'):
        Video3DLoss(auxiliary_layers=2)(output, vb)


def test_disabled_auxiliary_loss_does_not_train_auxiliary_3d_branch():
    router, _, vin, vb, *_ = fixture()
    total, _ = Video3DLoss(auxiliary_layers=1, auxiliary_weight=0)(router('video_3d', inputs=[vin]), vb)
    total.backward()
    assert all(p.grad is None for p in router.video_head.reg_branches[0].parameters())
    assert router.video_head.reg_branches[1][-1].weight.grad.abs().sum() > 0


def test_runtime_rejects_decoder_loss_stage_mismatch_before_training():
    from types import SimpleNamespace
    from wilddet3d.training.callbacks import _runtime_metadata
    router, criterion, *_ = fixture()
    module = SimpleNamespace(model=router, loss_module=criterion)
    assert _runtime_metadata(module)['video_decoder']['auxiliary_layers'] == 1
    criterion.video_loss.auxiliary_layers = 0
    with pytest.raises(ValueError, match='stage counts differ'):
        _runtime_metadata(module)
