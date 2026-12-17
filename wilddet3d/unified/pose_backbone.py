"""Frozen WT3D / SAM3.1 ViT trunk as a drop-in feature backbone for F2G-Pose.

F2G-Pose (arXiv 2610.31623) lifts frozen RADIO v2.5-L features (layers 8/16/23 of 24,
1024-d, 16-px patches) onto the observed points of a 336x336 object crop. This module
exposes the same ``forward_intermediates(rgb01, indices) -> (None, [B,1024,h,w] list)``
API for the SAM3.1 ViT trunk, so the only backbone-specific constant left in F2G is the
patch size (14 here).

The trunk is built at 336 px, its own pretraining size (``pretrain_img_size=336``: the
absolute position embedding is tiled per 24x24 window, and a 336 crop is one window), so
a 336 crop gives a native 24x24 grid without resizing. Weights:

- ``sam31``: the public SAM3.1 checkpoint (detector trunk), i.e. no 3D training;
- ``v3``: WildTrack3D v3 (trunk blocks 28-31 trained on our 3D data);
- any other path: a Lightning checkpoint holding a unified-model trunk.

Default layers 15/23/31 are three of the trunk's four global-attention blocks (7/15/23/31),
the analogue of RADIO's 8/16/23 of 24; block 31 is the last WT3D-trained block.
"""
from __future__ import annotations

import torch
from torch import nn
import os

from ..paths import ws

SAM31 = os.environ.get('WT3D_SAM31_CKPT') or ws('sam3.1-training/checkpoints/sam3.1_multiplex.pt')
WT3D_V3 = os.environ.get('WT3D_POSE_INIT') or ws('outputs/unified_s2/runs/s2_v3/epoch=3-step=1556.ckpt')
TRUNK_PREFIXES = ('detector.backbone.vision_backbone.trunk.',                     # SAM3.1 release
                  'model.model.track.tracker.backbone.vision_backbone.trunk.')     # unified Lightning ckpt
DEFAULT_INDICES = (15, 23, 31)


def build_trunk(img_size: int = 336) -> nn.Module:
    """SAM3.1's ViT (sam3.model_builder._create_vit_backbone) at ``img_size``, no act-checkpointing."""
    from sam3.model.vitdet import ViT
    return ViT(img_size=img_size, pretrain_img_size=336, patch_size=14, embed_dim=1024, depth=32,
               num_heads=16, mlp_ratio=4.625, norm_layer='LayerNorm', drop_path_rate=0.0, qkv_bias=True,
               use_abs_pos=True, tile_abs_pos=True, global_att_blocks=(7, 15, 23, 31), rel_pos_blocks=(),
               use_rope=True, use_interp_rope=True, window_size=24, pretrain_use_cls_token=True,
               retain_cls_token=False, ln_pre=True, ln_post=False, return_interm_layers=False,
               bias_patch_embed=False, compile_mode=None, use_fa3=False, use_rope_real=False,
               use_act_checkpoint=False)


def trunk_state_dict(weights: str) -> dict:
    path = {'sam31': SAM31, 'v3': WT3D_V3}.get(weights, weights)
    ckpt = torch.load(path, map_location='cpu', weights_only=False)
    sd = ckpt.get('state_dict', ckpt.get('model', ckpt))
    for prefix in TRUNK_PREFIXES:
        trunk = {k[len(prefix):]: v for k, v in sd.items() if k.startswith(prefix)}
        if trunk:
            return trunk
    raise KeyError(f'no ViT trunk under {TRUNK_PREFIXES} in {path}')


class TrunkFeatures(nn.Module):
    """Frozen SAM3.1-architecture trunk returning intermediate block maps for F2G-Pose."""

    patch_size = 14
    out_channels = 1024

    def __init__(self, weights: str = 'v3', img_size: int = 336, compile_blocks: bool = False):
        super().__init__()
        self.trunk = build_trunk(img_size)
        state = trunk_state_dict(weights)
        params = dict(self.trunk.named_parameters())
        missing = sorted(set(params) - set(state))
        if missing:
            raise KeyError(f'trunk weights missing {len(missing)} parameters, e.g. {missing[:3]}')
        # Only parameters: RoPE tables are buffers derived from img_size (1008 in the checkpoints).
        self.trunk.load_state_dict({k: state[k] for k in params}, strict=False)
        self.weights = weights
        self.img_size = img_size
        self.register_buffer('mean', torch.tensor([0.5, 0.5, 0.5]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer('std', torch.tensor([0.5, 0.5, 0.5]).view(1, 3, 1, 1), persistent=False)
        self.requires_grad_(False)
        self.eval()
        if compile_blocks:  # 145 -> 94 ms at B=64 bf16; error vs fp32 equals eager bf16's (rel L2 4.4% vs 4.5%)
            self.trunk.blocks = nn.ModuleList([torch.compile(b) for b in self.trunk.blocks])

    @torch.no_grad()
    def forward_intermediates(self, rgb01: torch.Tensor, indices=DEFAULT_INDICES):
        """rgb01 [B,3,S,S] in [0,1] (S = img_size) -> (None, [[B,1024,S/14,S/14] per index])."""
        if rgb01.shape[-2:] != (self.img_size, self.img_size):
            raise ValueError(f'expected {self.img_size}x{self.img_size} crops, got {tuple(rgb01.shape[-2:])}')
        trunk = self.trunk
        x = trunk.patch_embed((rgb01.float() - self.mean) / self.std)
        h, w = x.shape[1], x.shape[2]
        from sam3.model.vitdet import get_abs_pos
        x = trunk.ln_pre(x + get_abs_pos(trunk.pos_embed, trunk.pretrain_use_cls_token, (h, w),
                                          trunk.retain_cls_token, tiling=trunk.tile_abs_pos))
        wanted, feats = set(indices), {}
        for i, blk in enumerate(trunk.blocks[:max(indices) + 1]):
            x = blk(x)
            if i in wanted:
                feats[i] = x.permute(0, 3, 1, 2).contiguous()
        return None, [feats[i] for i in indices]
