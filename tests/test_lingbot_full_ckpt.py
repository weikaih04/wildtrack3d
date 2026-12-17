"""UNIFIED_LINGBOT_FULL_CKPT=1: `_checkpoint_block` around LingBot's neck + depth head (ConvStack, list in / list out) and
an encoder block whose input does not require grad (block 0 after the frozen patch embedding) must give the same outputs
and parameter / input gradients as the default. CPU fp64 (exact up to summation order)."""
import copy
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'third_party' / 'lingbot_depth'))
from mdm.model.modules_decoder import ConvStack                       # noqa: E402
from mdm.model.dinov2_rgbd.layers.block import NestedTensorBlock     # noqa: E402

from wilddet3d.unified.model import _checkpoint_block                # noqa: E402


def _grads(mods, extra=()):
    return [p.grad.clone() for m in mods for p in m.parameters()] + [t.grad.clone() for t in extra]


def test_neck_head_and_block():
    torch.manual_seed(0)
    neck = ConvStack(dim_in=[66, 2, 2, 2, 2], dim_res_blocks=[128, 64, 64, 32, 32], dim_out=[None] * 5,
                     resamplers=['conv_transpose'] * 4, num_res_blocks=2).double()
    head = ConvStack(dim_in=[None] * 5, dim_res_blocks=[128, 64, 64, 32, 32], dim_out=[None, None, None, None, 1],
                     resamplers=['conv_transpose'] * 4, num_res_blocks=1).double()
    block = NestedTensorBlock(dim=64, num_heads=4, mlp_ratio=4.0, qkv_bias=True, init_values=1.0).double()
    tokens = torch.randn(2, 48, 64, dtype=torch.float64)                # no requires_grad (frozen patch embed)
    h, w = 6, 8
    uv = [torch.randn(2, 2, h * 2**i, w * 2**i, dtype=torch.float64) for i in range(5)]

    def run(neck, head, block):
        for m in (neck, head, block):
            m.zero_grad(set_to_none=True)
        x = block(tokens)                                               # [2, 48, 64]
        feat = x.transpose(1, 2).reshape(2, 64, h, w)
        feats = [torch.cat([feat, uv[0]], 1)] + uv[1:]
        out = head(neck(feats))[-1]
        (out ** 2).mean().backward()
        return out.detach(), _grads((neck, head, block))

    o1, g1 = run(neck, head, block)
    n2, h2, b2 = copy.deepcopy(neck), copy.deepcopy(head), copy.deepcopy(block)
    for m in (n2, h2, b2):
        _checkpoint_block(m)
    o2, g2 = run(n2, h2, b2)
    out_d = (o1 - o2).abs().max().item()
    grad_d = max((a - b).abs().max().item() for a, b in zip(g1, g2))
    print(f'output |diff| {out_d:.3e}, max grad |diff| {grad_d:.3e}, {len(g1)} grads')
    assert len(g1) == len(g2) and out_d == 0.0 and grad_d <= 1e-12, (out_d, grad_d)


if __name__ == '__main__':
    test_neck_head_and_block()
