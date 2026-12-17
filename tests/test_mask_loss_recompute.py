"""UNIFIED_MASK_LOSS_RECOMPUTE=1: dropping the stored full-resolution multimask logits and recomputing them (bilinear
upsampling of the kept low-res logits) inside a checkpoint of the native mask loss must give the same loss and the
same gradients as the default path. CPU fp32 (the native path casts to fp32)."""
import torch
from torch.utils.checkpoint import checkpoint

from wilddet3d.loss.native_mask_video_loss import NativeMaskVideoLoss
from wilddet3d.tracking.native_mask_tracker import _drop_recomputable_high_res, upsample_multimasks


def test_recompute_equivalent():
    torch.manual_seed(0)
    loss = NativeMaskVideoLoss.__new__(NativeMaskVideoLoss)
    torch.nn.Module.__init__(loss)
    from training.loss_fns import MultiStepMultiMasksAndIous
    loss.native_mask_loss = MultiStepMultiMasksAndIous(
        weight_dict={'loss_mask': 20., 'loss_dice': 1., 'loss_iou': 1., 'loss_class': 0.},
        supervise_all_iou=True, iou_use_l1_loss=True, pred_obj_scores=True)
    n, m, size = 5, 3, (64, 64)
    leaf_low = torch.randn(n, m, 16, 16, requires_grad=True)
    leaf_iou = torch.rand(n, m, requires_grad=True)
    leaf_score = torch.randn(n, 1, requires_grad=True)
    target = torch.rand(n, *size) > 0.6
    keep = torch.tensor([True, False, True, True, False])

    def native():
        low = leaf_low * 1.0                                         # non-leaf, as in the model
        return {'multistep_pred_multimasks': [low], 'multistep_pred_multimasks_high_res': [upsample_multimasks(low, size)],
                'multistep_pred_ious': [leaf_iou * 1.0], 'multistep_object_score_logits': [leaf_score * 1.0]}

    def grads(value):
        for p in (leaf_low, leaf_iou, leaf_score):
            p.grad = None
        value.backward()
        # loss_class has weight 0, so the score logits may get no gradient in either path
        return [torch.zeros_like(p) if p.grad is None else p.grad.clone() for p in (leaf_low, leaf_iou, leaf_score)]

    out = native()
    sel = {k: [v[keep] for v in out[k]] for k in
           ('multistep_pred_multimasks_high_res', 'multistep_pred_ious', 'multistep_object_score_logits')}
    ref = loss.native_mask_loss._forward(sel, target[keep], 3.0)['core_loss']
    g_ref = grads(ref)

    out = native()
    _drop_recomputable_high_res(out)
    assert 'multistep_pred_multimasks_high_res' not in out and out['multistep_high_res_size'] == size
    new = checkpoint(loss._recomputed_core_loss, [v[keep] for v in out['multistep_pred_multimasks']],
                     [v[keep] for v in out['multistep_pred_ious']], [v[keep] for v in out['multistep_object_score_logits']],
                     target[keep], out['multistep_high_res_size'], 3.0, use_reentrant=False)
    g_new = grads(new)
    d = max((a - b).abs().max().item() for a, b in zip(g_ref, g_new))
    print(f'loss {ref.item():.6f} vs {new.item():.6f}, max grad |diff| {d:.3e}')
    assert ref.item() == new.item() and d == 0.0

    # a stored high-res that is not the upsampling (mask-as-output frames) is kept
    out = native()
    out['multistep_pred_multimasks_high_res'] = [out['multistep_pred_multimasks_high_res'][0] + 1]
    _drop_recomputable_high_res(out)
    assert 'multistep_pred_multimasks_high_res' in out


if __name__ == '__main__':
    test_recompute_equivalent()
