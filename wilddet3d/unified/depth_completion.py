"""Evaluation-only depth completion of the test depth maps with LingBot-Depth (depth-completion model).

Used by the 'depth_dc' and 'depth_lb' evaluation modes: the image region of every test image (padding removed)
and its measured depth go through LingBot-Depth's `infer`; holes are filled with its prediction,
measured pixels keep their value ('depth_dc') or are replaced by the LingBot output too
('depth_lb', refinement), padding stays invalid. Images without any measured depth stay
without depth (no monocular estimate is passed off as input depth).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import torch

LINGBOT_MODEL = 'robbyant/lingbot-depth-postrain-dc-vitl14'
LINGBOT_CODE = Path(__file__).resolve().parents[3] / 'WildDet3D/third_party/lingbot_depth'
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class LingbotCompleter:
    def __init__(self, device, model=None):
        code = os.environ.get('UNIFIED_LINGBOT_CODE', str(LINGBOT_CODE))
        if code not in sys.path:
            sys.path.append(code)
        from mdm.model.v2 import MDMModel
        self.model = MDMModel.from_pretrained(model or os.environ.get('UNIFIED_LINGBOT_MODEL', LINGBOT_MODEL))
        self.model = self.model.to(device).eval()
        self.device = device

    @torch.no_grad()
    def complete(self, images, depth, padding, keep_measured=True):
        """images [B,3,H,W] ImageNet-normalised; depth [B,1,H,W] metres (<=0 / non-finite invalid);
        padding per image [left, right, top, bottom] or None. Returns completed depth [B,1,H,W]:
        measured pixels keep their value (keep_measured) or are replaced by the LingBot output too
        (refinement); pixels LingBot masks out keep the measurement."""
        B, _, H, W = images.shape
        mean = images.new_tensor(IMAGENET_MEAN).view(3, 1, 1)
        std = images.new_tensor(IMAGENET_STD).view(3, 1, 1)
        out = torch.zeros_like(depth, dtype=torch.float32)
        for b in range(B):
            left, right, top, bottom = [int(x) for x in padding[b]] if padding and padding[b] is not None else (0,) * 4
            ys, xs = slice(top, H - bottom), slice(left, W - right)
            d = depth[b, 0, ys, xs].float()
            valid = torch.isfinite(d) & (d > 0)
            if not bool(valid.any()):
                continue
            rgb = (images[b, :, ys, xs].float() * std + mean).clamp(0, 1)
            d_in = torch.where(valid, d, torch.zeros_like(d))
            pred = self.model.infer(rgb[None].to(self.device), depth_in=d_in[None].to(self.device),
                                    apply_mask=True, enable_depth_mask=False)['depth'][0].float()
            pred = torch.where(torch.isfinite(pred) & (pred > 0), pred, torch.zeros_like(pred))
            pred = pred.to(d.device)
            if keep_measured:
                out[b, 0, ys, xs] = torch.where(valid, d, pred)
            else:
                out[b, 0, ys, xs] = torch.where(pred > 0, pred, torch.where(valid, d, pred))
        return out
