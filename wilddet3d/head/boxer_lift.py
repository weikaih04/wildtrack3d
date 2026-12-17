"""Boxer box lifting (encode + query) on tracker features and patch depth.

FeedForward, Attention, AttentionBlockV2 and generate_patch_centers are copied
verbatim from facebookresearch/boxer, commit
1f86542dc342a4b1d474c87c97c5d1d6566d9148, boxernet/boxernet.py:
    Copyright (c) Meta Platforms, Inc. and affiliates.
    Licensed under CC BY-NC 4.0 (non-commercial use only); see
    https://github.com/facebookresearch/boxer/blob/main/LICENSE
BoxerLift mirrors BoxerNet.encode/query (same token layout, input2emb,
in_depth self-attention, query2emb on normalised (xmin, xmax, ymin, ymax),
cross_depth cross-attention). tests/test_boxer_lift.py checks bit-equality
against the pinned checkout.

Deliberate differences, all forced by the WildTrack setting:
- image features are the frozen-path SAM3.1 tracker features (detached, as
  Boxer runs DINOv3 under no_grad) instead of DINOv3;
- rays are Pluecker (d, o x d) in the camera frame from a pinhole K (no
  gravity is available), so o = 0 and m = 0 exactly as in Boxer's
  camera-centred voxel frame; only the rotation of d differs;
- the output query feeds the existing WildDet 3D regression/quality branches
  (full rotation, clip-start policy) instead of Boxer's gravity-yaw AleHead;
- query_mode='box_token' optionally adds the tracker object token to the box
  query (temporal identity); 'box' is Boxer's query.
- with_depth=False (WildTrack3D 2026-10-22) drops Boxer's patch-depth column from
  the input tokens; the default keeps Boxer's layout.
"""
from __future__ import annotations

import torch
from torch import nn

# ---------------------------------------------------------------------------
# Verbatim from boxer/boxernet/boxernet.py @1f86542 (CC BY-NC 4.0)
# ---------------------------------------------------------------------------


class FeedForward(nn.Module):
    def __init__(self, dim, hidden_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, dim),
        )

    def forward(self, x):
        return self.net(x)


class Attention(nn.Module):
    def __init__(self, dim, heads, dim_head):
        super().__init__()
        inner_dim = dim_head * heads
        self.heads = heads
        self.scale = dim_head**-0.5
        self.norm = nn.LayerNorm(dim)
        self.attend = nn.Softmax(dim=-1)
        self.to_q = nn.Linear(dim, inner_dim, bias=False)
        self.to_k = nn.Linear(dim, inner_dim, bias=False)
        self.to_v = nn.Linear(dim, inner_dim, bias=False)
        self.to_out = nn.Linear(inner_dim, dim, bias=False)

    def forward(self, x, y):
        # Pre-norm (apply norm before attention) as in https://arxiv.org/abs/2002.04745.
        x = self.norm(x)
        y = self.norm(y)
        # Compute Q,K,V matrices.
        q = self.to_q(x)
        k = self.to_k(y)
        v = self.to_v(y)
        # Split into separate heads.
        B, N_q, _ = q.shape
        N_kv = k.shape[1]
        q = q.view(B, N_q, self.heads, -1).transpose(1, 2)
        k = k.view(B, N_kv, self.heads, -1).transpose(1, 2)
        v = v.view(B, N_kv, self.heads, -1).transpose(1, 2)
        # Compute softmax(Q*K^T / sqrt(D))*V
        out = torch.nn.functional.scaled_dot_product_attention(q, k, v)
        # Combine the multi-headed output.
        out = out.transpose(1, 2).contiguous().view(B, N_q, -1)
        return self.to_out(out)


class AttentionBlockV2(nn.Module):
    def __init__(self, dim=256, depth=6, heads=4, mlp_mult=4):
        """Vanilla transformer implementation.
        Inputs:
          dim - dimensionality of attention and mlp (shared for simplicity)
          depth - number of layers
          heads - number of attention heads
        """
        super().__init__()
        assert dim % heads == 0
        dim_head = int(dim // heads)
        dim_mlp = dim * mlp_mult
        self.layers = nn.ModuleList([])
        for _ in range(depth):
            self.layers.append(
                nn.ModuleList(
                    [
                        Attention(
                            dim,
                            heads=heads,
                            dim_head=dim_head,
                        ),
                        FeedForward(dim, dim_mlp),
                    ]
                )
            )

    def forward(self, x, y=None):
        """If y not provided this is self-attention; otherwise is cross-attention.

        For cross-attention, the queries should be independent, so changing the value of
        one query should not affect the other queries.

        Inputs:
            x: BxNxD batch of query tokens, D is dimenionality of each token (maps to Q)
            y: optional BxMxD batch input tokens, D is dim of each token (maps to K, V)
        Outputs:
            out: BxNxD tensor of transformed queries, same shape as x

        """
        if y is None:
            y = x  # Self-attention.

        for attn, ff in self.layers:
            x = attn(x, y) + x
            x = ff(x) + x
        return x


def generate_patch_centers(B, fH, fW, patch_size, device):
    """
    Generate coordinates (d, m) for rays in a batch of posed images.

    Args:
        B : int
            Batch size (number of images)
        fH, fW : int
            Height and width of the image grid
        patch_size : int
            Size of patches
        device : str
            "cpu" or "cuda"
    Returns:
        uv : (B, fH*fW, 2) tensor

    """
    # get patch centers in pixel coords.
    yy, xx = torch.meshgrid(
        torch.arange(0, fH * patch_size, step=patch_size, device=device),
        torch.arange(0, fW * patch_size, step=patch_size, device=device),
        indexing="ij",
    )
    xx, yy = xx + patch_size / 2, yy + patch_size / 2
    uv = torch.stack([xx, yy], dim=-1)  # (fW, fH, 2)
    uv = torch.reshape(uv, (fH * fW, 2))  # (fH*fW, 2)
    # repeat for batch
    uv = uv.unsqueeze(0).expand(B, fH * fW, 2).contiguous()  # (B, fH*fW, 2)
    return uv

# ---------------------------------------------------------------------------
# End of verbatim Boxer code
# ---------------------------------------------------------------------------


def pinhole_plucker_encoding(intrinsics, fH, fW, patch_size, image_hw=None):
    """Boxer's generate_plucker_encoding for a pinhole camera with T_vc = identity.

    intrinsics: (B, 3, 3) input-pixel K. Returns (B, fH*fW, 6) = (d, o x d), d unit,
    o = 0 (camera centre). Matches Boxer with CameraTW.from_surreal(type_str='pinhole'),
    including its ray validity: in_image (0 <= uv <= size-1) and in_radius, where the
    pinhole valid radius is sqrt((W/2)^2 + (H/2)^2) + 1 measured from the principal
    point (so corner patches can be zeroed when the principal point is off-centre).
    """
    K = intrinsics.float()
    B = K.shape[0]
    uv = generate_patch_centers(B, fH, fW, patch_size, K.device).to(K.dtype)
    fx, fy = K[:, 0, 0, None], K[:, 1, 1, None]
    cx, cy = K[:, 0, 2, None], K[:, 1, 2, None]
    dirs = torch.stack([(uv[..., 0] - cx) / fx, (uv[..., 1] - cy) / fy, torch.ones_like(uv[..., 0])], dim=-1)
    dirs = dirs / (dirs.norm(dim=-1, keepdim=True) + 1e-8)
    moment = torch.cross(torch.zeros_like(dirs), dirs, dim=-1)
    plucker = torch.cat([dirs, moment], dim=-1)
    H, W = (fH * patch_size, fW * patch_size) if image_hw is None else image_hw
    size = uv.new_tensor([W, H])
    in_image = torch.all((uv >= 0) & (uv <= size - 1), dim=-1)
    radius = torch.sqrt(uv.new_tensor((W / 2.0) ** 2 + (H / 2.0) ** 2)) + 1.0
    centre = torch.stack([K[:, 0, 2], K[:, 1, 2]], dim=-1)[:, None]
    in_radius = torch.linalg.norm((uv - centre) / radius, dim=-1, ord=2) < 1.0
    plucker[~(in_image & in_radius)] = 0.0
    plucker[torch.isnan(plucker)] = 0.0
    return plucker


def boxer_query_tokens(boxes_xyxy_px, image_hw):
    """Boxer.query normalisation. bb2d is (xmin, xmax, ymin, ymax) in pixels."""
    H, W = image_hw
    bb2d = boxes_xyxy_px[..., [0, 2, 1, 3]]
    query_tokens = bb2d.clone()
    query_tokens[..., :2] = (query_tokens[..., :2] + 0.5) / W
    query_tokens[..., 2:] = (query_tokens[..., 2:] + 0.5) / H
    return query_tokens


class BoxerLift(nn.Module):
    """BoxerNet encode/query with WildTrack inputs; returns per-object 3D query features."""

    def __init__(self, feat_dim=256, *, dim=768, in_depth=2, cross_depth=6, with_ray=True,
                 patch_size=14, query_mode='box', token_dim=256, out_dim=256, with_depth=True):
        super().__init__()
        if query_mode not in ('box', 'box_token'):
            raise ValueError("query_mode must be 'box' or 'box_token'")
        assert cross_depth >= 1, "cross_depth must be at least 1"
        self.dim, self.heads = dim, dim // 64
        self.in_depth, self.cross_depth = in_depth, cross_depth
        self.with_ray, self.patch_size, self.query_mode = bool(with_ray), int(patch_size), query_mode
        self.with_depth = bool(with_depth)
        self.in_dim = feat_dim + (1 if self.with_depth else 0) + (6 if self.with_ray else 0)
        self.query_dim = 4
        self.input2emb = nn.Linear(self.in_dim, dim)
        self.query2emb = nn.Linear(self.query_dim, dim)
        if in_depth > 0:
            self.self_attn = AttentionBlockV2(dim, in_depth, self.heads)
        self.cross_attn = AttentionBlockV2(dim, cross_depth, self.heads)
        self.token2emb = nn.Linear(token_dim, dim) if query_mode == 'box_token' else None
        self.out_proj = nn.Linear(dim, out_dim)

    trunk_grad = False   # True: the image features keep their graph (3D losses reach the trained ViT blocks)

    def tokens(self, features, depth_patch, intrinsics, image_hw=None):
        """Boxer's x = cat([image feature, patch depth (-1 missing), rays]); the image features are
        detached (Boxer runs DINOv3 under no_grad) unless ``trunk_grad``."""
        B, C, fH, fW = features.shape
        if depth_patch.shape != (B, 1, fH, fW):
            raise ValueError('patch depth must share the feature grid')
        feat = features if self.trunk_grad else features.detach()
        feat = feat.float().reshape(B, C, fH * fW).permute(0, 2, 1)
        with torch.no_grad():
            depth = depth_patch.detach().float().reshape(B, 1, fH * fW).permute(0, 2, 1)
            rest = [depth] if self.with_depth else []
            if self.with_ray:
                rest.append(pinhole_plucker_encoding(intrinsics, fH, fW, self.patch_size, image_hw))
        return torch.cat([feat, *rest], dim=-1)

    def encode(self, features, depth_patch, intrinsics, image_hw=None):
        input_enc = self.input2emb(self.tokens(features, depth_patch, intrinsics, image_hw))
        if self.in_depth > 0:
            input_enc = self.self_attn(input_enc)
        return input_enc

    def query(self, input_enc, boxes_xyxy_px, image_hw, object_tokens=None):
        with torch.no_grad():
            query_tokens = boxer_query_tokens(boxes_xyxy_px.detach().float(), image_hw)
        query = self.query2emb(query_tokens)
        if self.token2emb is not None:
            if object_tokens is None:
                raise ValueError("query_mode='box_token' requires object tokens")
            query = query + self.token2emb(object_tokens)
        query = self.cross_attn(query, input_enc)
        return query

    def forward(self, features, depth_patch, intrinsics, boxes_xyxy_px, image_hw, object_tokens=None):
        return self.out_proj(self.query(self.encode(features, depth_patch, intrinsics, image_hw), boxes_xyxy_px,
                                        image_hw, object_tokens))
