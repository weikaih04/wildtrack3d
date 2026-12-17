"""UNIFIED_LIFT_ATTN_CKPT=1 (per-layer activation checkpointing of the lift's biased cross-attention) must give the
same outputs and gradients as the default. Runs on CPU (float64 and float32) and, if available, one GPU (bf16
autocast, as in training).
    python tests/test_lift_attn_ckpt.py   (or pytest)"""
import copy
import os

import torch

from wilddet3d.head.boxer_lift import AttentionBlockV2
from wilddet3d.unified.lift3d import biased_cross_attention

TOL = {'cpu-float64': 1e-10, 'cpu-float32': 1e-5}   # max abs difference allowed (CPU is deterministic: measured 0)
# GPU (bf16 autocast): the forward must be bit-identical; the efficient-attention backward is not deterministic run to
# run (atomics), so gradients must stay within 2x the DEFAULT code's own run-to-run difference, measured in the test.


def _run(block, scales, x, y, bias, switch, device, autocast):
    os.environ['UNIFIED_LIFT_ATTN_CKPT'] = '1' if switch else '0'
    block, scales = copy.deepcopy(block), scales.detach().clone().requires_grad_(True)
    x, y = x.detach().clone().requires_grad_(True), y.detach().clone().requires_grad_(True)
    with torch.autocast(device, dtype=torch.bfloat16, enabled=autocast):
        out = biased_cross_attention(block, x, y, [(bias, scales), (bias.flip(-1), scales * 0.5)])
    loss = (out.float() ** 2).mean() + out.float().sum() * 1e-3
    loss.backward()
    grads = {'x': x.grad, 'y': y.grad, 'scales': scales.grad}
    grads.update({n: p.grad for n, p in block.named_parameters()})
    return out.detach(), grads


def _compare(device, dtype, autocast, B=2, Q=7, N=96):
    torch.manual_seed(0)
    block = AttentionBlockV2(256, 6, 4).to(device=device, dtype=dtype)
    scales = torch.rand(6, device=device, dtype=dtype)
    x = torch.randn(B, Q, 256, device=device, dtype=dtype)
    y = torch.randn(B, N, 256, device=device, dtype=dtype)
    bias = torch.rand(B, Q, N, device=device, dtype=dtype)
    o0, g0 = _run(block, scales, x, y, bias, False, device, autocast)
    o1, g1 = _run(block, scales, x, y, bias, True, device, autocast)
    worst = {'out': (o0.float() - o1.float()).abs().max().item()}
    for k in g0:
        a, b = g0[k], g1[k]
        assert (a is None) == (b is None), k
        if a is not None:
            worst[k] = (a.float() - b.float()).abs().max().item()
    os.environ.pop('UNIFIED_LIFT_ATTN_CKPT', None)
    return max(worst.values()), len(worst)


def test_cpu_float64():
    worst, n = _compare('cpu', torch.float64, False)
    assert worst <= TOL['cpu-float64'], worst


def test_cpu_float32():
    worst, n = _compare('cpu', torch.float32, False)
    assert worst <= TOL['cpu-float32'], worst


def _cuda_check(B=8, Q=16, N=5184):
    torch.manual_seed(0)
    dev = 'cuda'
    block = AttentionBlockV2(256, 6, 4).to(dev)
    scales, x = torch.rand(6, device=dev), torch.randn(B, Q, 256, device=dev)
    y, bias = torch.randn(B, N, 256, device=dev), torch.rand(B, Q, N, device=dev)
    runs = {(s, i): _run(block, scales, x, y, bias, s, dev, True) for s in (False, True) for i in (0, 1)}

    def gdiff(a, b):
        return max((runs[a][1][k].float() - runs[b][1][k].float()).abs().max().item()
                   for k in runs[a][1] if runs[a][1][k] is not None)
    noise = gdiff((False, 0), (False, 1))
    out_diff = (runs[(False, 0)][0].float() - runs[(True, 0)][0].float()).abs().max().item()
    grad_diff = gdiff((False, 0), (True, 0))
    os.environ.pop('UNIFIED_LIFT_ATTN_CKPT', None)
    return out_diff, grad_diff, noise


def test_cuda_bf16():
    if not torch.cuda.is_available():
        return
    out_diff, grad_diff, noise = _cuda_check()
    assert out_diff == 0.0, out_diff
    assert grad_diff <= 2 * max(noise, 1e-6), (grad_diff, noise)


if __name__ == '__main__':
    for name, args in [('cpu-float64', ('cpu', torch.float64, False)), ('cpu-float32', ('cpu', torch.float32, False))]:
        worst, n = _compare(*args)
        print(f'{name}: max |diff| over output + {n - 1} gradients = {worst:.3e} (tolerance {TOL[name]:.0e})',
              'OK' if worst <= TOL[name] else 'FAIL')
    if torch.cuda.is_available():
        out_diff, grad_diff, noise = _cuda_check()
        ok = out_diff == 0.0 and grad_diff <= 2 * max(noise, 1e-6)
        print(f'cuda-bf16: output |diff| = {out_diff:.3e} (must be 0); max grad |diff| default vs ckpt = {grad_diff:.3e}, '
              f'default vs default (run-to-run noise) = {noise:.3e} (must be <= 2x noise)', 'OK' if ok else 'FAIL')


# ---------------------------------------------------------------------------------------------------------------------
# UNIFIED_LINGBOT_BLOCK_CKPT=1: LingBot's own non-reentrant wrapper around the trainable encoder blocks. The block input
# does not require grad (the blocks before are frozen), the case where a reentrant checkpoint would drop the parameter
# gradients; the test checks that every parameter gradient exists and matches.
def _lingbot_block_check(device, dtype, autocast, N=1024):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'third_party' / 'lingbot_depth'))
    from mdm.model.dinov2_rgbd.layers.block import NestedTensorBlock
    from mdm.model.utils import wrap_module_with_gradient_checkpointing
    torch.manual_seed(0)
    ref = NestedTensorBlock(dim=1024, num_heads=16, mlp_ratio=4.0, qkv_bias=True, init_values=1.0).to(device, dtype)
    x = torch.randn(2, N, 1024, device=device, dtype=dtype)       # no requires_grad: output of a frozen block

    def run(block):
        block.zero_grad(set_to_none=True)
        with torch.autocast(device, dtype=torch.bfloat16, enabled=autocast):
            out = block(x)
        (out.float() ** 2).mean().backward()
        return out.detach().float(), {n: p.grad for n, p in block.named_parameters()}
    a = copy.deepcopy(ref); b = wrap_module_with_gradient_checkpointing(copy.deepcopy(ref)); c = copy.deepcopy(ref)
    oa, ga = run(a); ob, gb = run(b); oc, gc = run(c)
    assert all(g is not None for g in gb.values()), 'checkpointed block lost parameter gradients'
    gd = lambda g1, g2: max((g1[k].float() - g2[k].float()).abs().max().item() for k in g1)
    return (oa - ob).abs().max().item(), gd(ga, gb), gd(ga, gc), len(ga)


def test_lingbot_block_cpu():
    out_d, grad_d, _, _ = _lingbot_block_check('cpu', torch.float64, False, N=64)
    assert out_d <= 1e-10 and grad_d <= 1e-10, (out_d, grad_d)


def test_lingbot_block_cuda():
    if not torch.cuda.is_available():
        return
    out_d, grad_d, noise, _ = _lingbot_block_check('cuda', torch.float32, True)
    assert out_d == 0.0 and grad_d <= 2 * max(noise, 1e-6), (out_d, grad_d, noise)


if __name__ == '__main__':
    o, g, _, n = _lingbot_block_check('cpu', torch.float64, False, N=64)
    print(f'lingbot-block cpu-float64: output |diff| {o:.3e}, max grad |diff| over {n} params {g:.3e}', 'OK' if max(o, g) <= 1e-10 else 'FAIL')
    if torch.cuda.is_available():
        o, g, noise, n = _lingbot_block_check('cuda', torch.float32, True)
        print(f'lingbot-block cuda-bf16: output |diff| {o:.3e} (must be 0); grad |diff| {g:.3e}, default run-to-run {noise:.3e}',
              'OK' if o == 0 and g <= 2 * max(noise, 1e-6) else 'FAIL')
