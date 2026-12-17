"""WildDet3D depth conditioning for the unified model (``depth_backend='lingbot'``).

The design is WildDet3D's (wilddet3d/model.py with the LingBot-Depth backend), with SAM3.1 as the
detector and the SAM3.1 native-mask tracker next to it:

- LingBot-Depth ViT-L/14 (``LingbotDepthBackend``, the WildDet3D settings: 2400 tokens, 256-d latents)
  encodes RGB + optional metric depth into depth latents on a ~49x49 grid. It is frozen: WildDet3D
  detaches the latents, so no 3D / detection loss ever reached it there either.
- ``EarlyDepthFusionLingbot`` (LayerNorm(latents) -> zero-init 1x1 conv, residual add) on every level
  of the DETECTOR's FPN. With ``tracker_fusion`` (UNIFIED_TRACKER_FUSION=1) a second,
  separate fusion layer of the same kind adds the latents to every raw level of the TRACKER's
  interactive / propagation necks (before its high-resolution projections), so SAM3.1's 2D mask
  tracking and memory also see depth; zero-init, so it starts as the unfused tracker.
- WildDet3D's ``Det3DHead`` prediction branch 0 (the only branch WildDet3D ever trained: SAM3 exports
  only the final decoder layer): query <- prompt(ray embeddings) <- prompt(depth latents) ->
  regression (Δ2D, log z, log dims, rot 6D) + 3D quality. Detector queries enter as they are; the
  tracker's object token goes through ``token2emb['tracker']`` (identity at init) first.
- Optional per-object 3D memory (``memory3d``, wilddet3d/unified/memory3d.py, dim 256) for the tracker:
  read after the depth prompt ('after', default: the memory has the last word before the regression,
  e.g. under occlusion) or before the camera prompt ('before', M2's position in the Boxer lift). With
  readout 'boxer' it is read by the Boxer query before the image cross-attention (memory_position unused).

The 72x72 patch-depth path, the Boxer lift and its depth MLPs are not used in this mode.
Interface: the same ``lift`` / ``head`` / ``box_coder`` / ``mem3d`` attributes the tracker branch reads
from ``UnifiedLift3D``, plus ``encode`` (LingBot), ``fuse`` (detector FPN) and ``detect``.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[3]
LINGBOT_CODE = ROOT / 'WildDet3D' / 'third_party' / 'lingbot_depth'
# MoGe (github.com/microsoft/moge) at d709076: the MoGe-2 loss API WildDet3D's LingBot losses call
# (invalid GT = inf, no mask argument). Only needed with lingbot_train.
MOGE_CODE = ROOT / 'WildDet3D' / 'third_party' / 'moge'
LINGBOT_MODEL = 'robbyant/lingbot-depth-postrain-dc-vitl14'
WILDDET3D_CKPT = ROOT / 'WildDet3D' / 'ckpt' / 'wilddet3d_alldata_all_prompt_v1.0.pt'
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
MEMORY_POSITIONS = ('after', 'before')
GEOM_LOSS_KEYS = ('depth_l1', 'depth_silog', 'affine_global', 'affine_local_4', 'affine_local_16', 'edge', 'mask_bce',
                  'camera_ray')   # LingbotDepthBackend._compute_losses


class DepthEncoding(NamedTuple):
    tokens: torch.Tensor     # [B, N, 256] LingBot depth latents (detached), N = gh * gw
    depth: torch.Tensor      # [B, 1, gh, gw] LingBot metric depth pooled to the latent grid, <=0 = none
    rays: torch.Tensor | None   # [B, N, 81] ray embeddings of the 3D head's camera prompt (readout 'wilddet3d')
    hw: tuple                # (gh, gw) latent grid
    depth_map: torch.Tensor | None = None   # [B, 1, H, W] LingBot metric depth (detached), centre pad = 0 (readout 'boxer')
    readout: object = None   # readout 'boxer': the Boxer lift's LiftEncoding (``readout_encode``)


READOUTS = ('wilddet3d', 'boxer')


def resample_latents(latents, grid_orig, hw_orig, offset, hw_pad, grid_pad):
    """Content-grid latents [1, ho*wo, C] (LingBot run on the unpadded image of hw_orig pixels) -> [1, hp*wp, C] on
    the padded image's token grid, each padded cell sampling the content latents at its own pixel centre (bilinear;
    cells whose centre is in the padding = 0). offset = (pad_top, pad_left) pixels; hw_pad the padded image size."""
    (ho, wo), (H, W), (top, left), (Hp, Wp), (hp, wp) = grid_orig, hw_orig, offset, hw_pad, grid_pad
    C = latents.shape[-1]
    x = latents.transpose(1, 2).reshape(1, C, ho, wo).float()
    cy = ((torch.arange(hp, device=x.device) + 0.5) * Hp / hp - top) / H        # content-normalised [0, 1]
    cx = ((torch.arange(wp, device=x.device) + 0.5) * Wp / wp - left) / W
    grid = torch.stack([(cx * 2 - 1)[None].expand(hp, wp), (cy * 2 - 1)[:, None].expand(hp, wp)], -1)[None]
    out = F.grid_sample(x, grid.float(), mode='bilinear', padding_mode='border', align_corners=False)
    inside = ((cy >= 0) & (cy <= 1))[:, None] & ((cx >= 0) & (cx <= 1))[None]
    out = out * inside.to(out.dtype)
    return out.flatten(2).transpose(1, 2).to(latents.dtype)


def install_aligned_repad(backend):
    """Replace LingbotDepthBackend._repad_depth_latents (WildDet3D's, unchanged in wilddet3d/depth/lingbot_backend.py)
    on this backend instance. WildDet3D pastes the content token grid (its own aspect, 2400 tokens) into the padded
    grid at the pad offset without resampling: tokens have different sizes in the two grids, so on a 16:9 frame in
    the 1008 centre pad the latents land up to ~300 px from their pixels (median ~180 px) and the right ~25% of the
    image gets none. Here every padded cell samples the content latents at its own position
    (``resample_latents``). The content size comes from the per-image crop the backend runs just before."""
    crop, state = backend._crop_padding_single, {}

    def crop_and_record(image, intrinsics, pad_info, H_pad, W_pad, *args, **kwargs):
        out = crop(image, intrinsics, pad_info, H_pad, W_pad, *args, **kwargs)
        state['crop'] = (int(out[2]), int(out[3]), int(pad_info[2]), int(pad_info[0]))
        return out

    def repad(depth_latents, base_h_orig, base_w_orig, base_h_pad, base_w_pad, pad_top, pad_left, H_pad, W_pad):
        crop_info = state.pop('crop', None)
        if crop_info is None:           # an image without padding: content grid = padded grid
            if (base_h_orig, base_w_orig) != (base_h_pad, base_w_pad):
                raise RuntimeError('LingBot repad without a preceding crop')
            return depth_latents
        H, W, top, left = crop_info
        if (top, left) != (int(pad_top), int(pad_left)):
            raise RuntimeError('LingBot repad does not follow the crop of the same image')
        return resample_latents(depth_latents, (base_h_orig, base_w_orig), (H, W), (top, left), (H_pad, W_pad),
                                (base_h_pad, base_w_pad))

    backend._crop_padding_single = crop_and_record
    backend._repad_depth_latents = repad
    backend._wt3d_aligned_repad = True
    return backend


MASK_ANCHORS = ('off', 'tracker', 'all')


def mask_log_anchor(depth_map, image_index, masks, *, max_side=288, min_pixels=4, chunk=64):
    """(log anchor depth [Q] metres, has [Q] bool): median of LingBot's full-resolution depth over each
    object's mask pixels (the 72x72 patch anchor averages object and background depth at
    box / patch edges, worst for small objects).

    depth_map [B,1,H,W] metres (<=0 none, centre pad 0); image_index [Q]; masks [Q,h,w] logits (>0 inside)
    or bool, any resolution. Both go to the mask grid capped at ``max_side`` (mask: area >= half; depth:
    nearest, so depth values are never mixed). The mask is eroded by one pixel against edge bleeding unless
    fewer than ``min_pixels`` valid pixels remain; an object with fewer than ``min_pixels`` valid pixels in
    its mask has no anchor (the caller falls back to the patch anchor)."""
    Q = len(image_index)
    out = torch.zeros(Q, device=depth_map.device)
    has = torch.zeros(Q, dtype=torch.bool, device=depth_map.device)
    if Q == 0:
        return out, has
    with torch.no_grad():
        h, w = masks.shape[-2:]
        s = min(1.0, max_side / max(h, w))
        gh, gw = max(1, round(h * s)), max(1, round(w * s))
        m = masks.detach()
        m = (m if m.dtype == torch.bool else m > 0).float()[:, None]
        m = (F.interpolate(m, size=(gh, gw), mode='area') if (gh, gw) != (h, w) else m) >= 0.5
        core = -F.max_pool2d(-m.float(), 3, 1, 1) > 0.5                       # one-pixel erosion
        d = F.interpolate(depth_map.float(), size=(gh, gw), mode='nearest')[:, 0]
        for i in range(0, Q, chunk):
            sl = slice(i, i + chunk)
            di = d[image_index[sl]]
            valid = di > 0
            inner, full = core[sl, 0] & valid, m[sl, 0] & valid
            use = torch.where((inner.flatten(1).sum(1) >= min_pixels)[:, None, None], inner, full)
            logd = torch.where(use, di.clamp_min(1e-3).log(), torch.full_like(di, float('nan'))).flatten(1)
            ok = use.flatten(1).sum(1) >= min_pixels
            out[sl] = torch.where(ok, logd.nanmedian(1).values.nan_to_num(0.), torch.zeros_like(out[sl]))
            has[sl] = ok
    return out, has


def _lingbot_import_path():
    code = os.environ.get('UNIFIED_LINGBOT_CODE', str(LINGBOT_CODE))
    if code not in sys.path:
        sys.path.append(code)


def _moge_losses():
    """moge.train.losses with the ``importance_sampling`` keyword WildDet3D passes to the local loss
    (False: MoGe-1's uniform anchor sampling over valid pixels, which the public code no longer has)."""
    code = os.environ.get('UNIFIED_MOGE_CODE', str(MOGE_CODE))
    if code not in sys.path:
        sys.path.append(code)
    import moge.train.losses as losses
    if not getattr(losses, '_wt3d_compat', False):
        local, importance = losses.affine_invariant_local_loss, losses.compute_anchor_sampling_weight

        def uniform(points, mask, radius_2d, radius_3d, num_test=64):
            weight = mask.float()
            return weight / weight.sum(dim=(-2, -1), keepdim=True).add(1e-7)

        def affine_invariant_local_loss(*args, importance_sampling=True, **kwargs):
            losses.compute_anchor_sampling_weight = importance if importance_sampling else uniform
            try:
                return local(*args, **kwargs)
            finally:
                losses.compute_anchor_sampling_weight = importance

        losses.affine_invariant_local_loss = affine_invariant_local_loss
        losses._wt3d_compat = True
    return losses


def lingbot_loss_weights(mode='wilddet3d'):
    """LingbotDepthBackend loss weights. 'wilddet3d': WildDet3D's training config (configs/base/model.py; the
    backend's own defaults are 10x for affine / edge); 'l1': LingBot's pretraining objective (tech report:
    L1 on valid GT pixels only)."""
    if mode not in ('wilddet3d', 'l1'):
        raise ValueError(f'unknown LingBot loss {mode!r}')
    w = 1.0 if mode == 'wilddet3d' else 0.0
    return dict(depth_loss_weight=1.0, silog_loss_weight=0.5 * w, affine_global_weight=w, affine_local_weight=w,
                edge_loss_weight=w, mask_loss_weight=0.1 * w, camera_loss_weight=w)


def sam_to_imagenet(images):
    """SAM normalisation ((x - 0.5) / 0.5) -> ImageNet normalisation (what LingBot de-normalises)."""
    x = images.float() * 0.5 + 0.5
    mean = x.new_tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = x.new_tensor(IMAGENET_STD).view(1, 3, 1, 1)
    return (x - mean) / std


def depth_from_patches(depth, coverage, image_hw, padding=None):
    """72x72 patch means [T,1,fh,fw] (metres, <=0 / non-finite = none) -> [T,1,H,W] metres, 0 = none.

    Each patch value fills its whole cell (the WildDet3D per-frame baseline feeds the cache the same
    way); cells without an observation (coverage 0) and the centre-pad border stay 0."""
    d = depth.float()
    valid = torch.isfinite(d) & (d > 0)
    if coverage is not None:
        valid &= coverage.float() > 0
    d = torch.where(valid, d, torch.zeros_like(d))
    H, W = image_hw
    full = F.interpolate(d, size=(H, W), mode='nearest')
    if padding is not None:
        left, right, top, bottom = (int(v) for v in padding)
        keep = torch.zeros(1, 1, H, W, dtype=torch.bool, device=full.device)
        keep[..., top:H - bottom, left:W - right] = True
        full = torch.where(keep, full, torch.zeros_like(full))
    return full


def pool_to_grid(depth, hw):
    """[B,1,H,W] metres (<=0 none) -> [B,1,gh,gw] mean of the valid pixels of each cell (0 if none)."""
    d = depth.float()
    valid = (d > 0).float()
    s = F.adaptive_avg_pool2d(d * valid, hw)
    n = F.adaptive_avg_pool2d(valid, hw)
    return torch.where(n > 0, s / n.clamp_min(1e-6), torch.zeros_like(s))


def _keep_mask(hw, generator, ratio_range, patch, device):
    """LingBot's masked mode (``_patch_mask_depth``): keep [H,W] with a random 60-90% of the 14x14
    patches zeroed."""
    H, W = hw
    gh, gw = H // patch, W // patch
    n = gh * gw
    lo, hi = ratio_range
    ratio = lo + (hi - lo) * float(torch.rand((), generator=generator))
    keep = torch.ones(n)
    keep[torch.randperm(n, generator=generator)[:int(n * ratio)]] = 0.
    keep = F.interpolate(keep.view(1, 1, gh, gw), size=(gh * patch, gw * patch), mode='nearest')
    return F.pad(keep, (0, W - gw * patch, 0, H - gh * patch), value=1.)[0, 0].to(device)


def _sensor_keep_mask(depth, generator, ratio, patch, padding=None):
    """LingBot's pretraining masking (tech report sec. 2.2) for one depth map [1,H,W] -> keep [H,W]: 14x14 patches
    without any valid depth are always masked, partially valid ones with p 0.75, and fully valid ones at random
    until ``ratio`` of the image's patches (centre padding [L,R,T,B] excluded) are masked."""
    H, W = depth.shape[-2:]
    gh, gw = H // patch, W // patch
    valid = (depth[0, :gh * patch, :gw * patch] > 0).float()
    frac = F.avg_pool2d(valid[None, None], patch)[0, 0].flatten().cpu()
    inside = torch.ones(gh, gw, dtype=torch.bool)
    if padding is not None:
        l, r, t, b = (int(v) for v in padding)
        ys, xs = (torch.arange(gh) + 0.5) * patch, (torch.arange(gw) + 0.5) * patch
        inside = ((ys >= t) & (ys < H - b))[:, None] & ((xs >= l) & (xs < W - r))[None, :]
    inside = inside.flatten()
    u = torch.rand(len(frac), generator=generator)
    masked = (frac == 0) | ((frac < 1) & (u < 0.75))
    need = int(round(float(inside.sum()) * ratio)) - int((masked & inside).sum())
    if need > 0:
        free = torch.nonzero(~masked & inside).flatten()
        masked[free[torch.randperm(len(free), generator=generator)[:need]]] = True
    keep = (~masked).float().view(1, 1, gh, gw)
    keep = F.interpolate(keep, size=(gh * patch, gw * patch), mode='nearest')
    return F.pad(keep, (0, W - gw * patch, 0, H - gh * patch), value=1.)[0, 0].to(depth.device)


def _per_image_padding(padding, B):
    """None | one [L,R,T,B] | a per-image list -> per-image list (or None)."""
    if padding is None:
        return None
    if torch.is_tensor(padding):
        padding = padding.tolist()
    padding = list(padding)
    if len(padding) == 4 and all(isinstance(v, (int, float)) for v in padding):
        return [list(padding)] * B
    if len(padding) != B:
        raise ValueError(f'{len(padding)} paddings for {B} images')
    return padding


class LingbotLift(nn.Module):
    kind = 'lingbot'

    def __init__(self, *, memory3d='off', memory_position='after', depth_policy=(0.7, 0.2),
                 mask_ratio_range=(0.6, 0.9), lingbot_fp32=True, box_coder=None, backend=None, lingbot_train=False,
                 box_query=False, readout='wilddet3d', readout_depth_tokens=True, readout_depth_query=True,
                 readout_latents=False, head_opts=None, tracker_fusion=False, mask_anchor='off',
                 latent_align=False, detector_fusion=True, readout_token_depth=True, tracker3d='off'):
        super().__init__()
        from wilddet3d.depth.depth_fusion import EarlyDepthFusionLingbot
        from wilddet3d.head import Det3DHead, Det3DCoder
        if memory_position not in MEMORY_POSITIONS:
            raise ValueError(f'memory_position must be one of {MEMORY_POSITIONS}')
        if backend is None:
            _lingbot_import_path()
            from wilddet3d.depth import LingbotDepthBackend
            # The WildDet3D settings (inference.py::build_model; loss weights from configs/base/model.py, the
            # backend's own defaults are 10x for affine / edge); weights come from
            # the WildDet3D checkpoint (load_wilddet3d_depth).
            backend = LingbotDepthBackend(
                pretrained_model=os.environ.get('UNIFIED_LINGBOT_MODEL', LINGBOT_MODEL), num_tokens=2400,
                target_latent_dim=256, **lingbot_loss_weights(os.environ.get('UNIFIED_LINGBOT_LOSS', 'wilddet3d')),
                monocular_prob=0.7,
                masked_prob=0.2, mask_ratio_range=(0.6, 0.9), mask_patch_size=14,
                detach_depth_latents=True, encoder_freeze_blocks=21)
        self.backend = backend
        if not lingbot_fp32:
            # LingBot under bf16 autocast, as WildDet3D trains it (MIXED_PRECISION=bf16): every LayerNorm in fp32
            # (WildDet3D's _upgrade_layernorms_to_fp32: bf16 variance overflow); its losses already run in fp32.
            from wilddet3d.model import _upgrade_layernorms_to_fp32
            _upgrade_layernorms_to_fp32(self.backend)
        # latent_align (UNIFIED_LATENT_ALIGN): put the latents of centre-padded images at their own
        # pixels (install_aligned_repad); WildDet3D's repad misplaces them on every non-square image.
        self.latent_align = bool(latent_align)
        if self.latent_align:
            install_aligned_repad(self.backend)
        # Saved with the weights: which latent placement the checkpoint was trained with (checkpoints from before
        # 2026-10-22 have no entry = WildDet3D's paste; scripts/unified/eval_s2_ckpt.py builds the model to match).
        self.register_buffer('latent_align_flag', torch.tensor(int(self.latent_align)), persistent=True)
        # lingbot_train: WildDet3D's setting - encoder blocks 0-20 (+ patch embedding) frozen by the backend's
        # encoder_freeze_blocks, blocks 21-23, norm, neck, depth / mask / intrinsic heads trained by LingBot's
        # own depth + camera losses (``geom_losses``); the latents stay detached from the 3D losses.
        # Otherwise the whole backend is frozen.
        self.lingbot_train = bool(lingbot_train)
        if not self.lingbot_train:
            self.backend.requires_grad_(False)
        self._geom_losses = []
        # detector_fusion=False (UNIFIED_DETECTOR_FUSION=0): SAM3.1 stays purely 2D, the depth only
        # reaches the 3D readout (latents + the depth anchor); fuse() then returns the FPN unchanged.
        self.fusion = EarlyDepthFusionLingbot(visual_dim=256, depth_dim=256, zero_init=True) if detector_fusion else None
        # Tracker-neck fusion (own weights: the tracker necks' features differ from the detector FPN's)
        self.tracker_fusion = (EarlyDepthFusionLingbot(visual_dim=256, depth_dim=256, zero_init=True)
                               if tracker_fusion else None)
        # v5 (UNIFIED_TRACKER3D): 3D into the tracker's own memory (wilddet3d/unified/tracker3d.py); owned here so its
        # parameters register once and reach DDP's zero anchor
        from .tracker3d import Tracker3D, parse_modes
        self.track3d = Tracker3D(parse_modes(tracker3d)) if parse_modes(tracker3d) else None
        self.box_coder = box_coder or Det3DCoder(canonical_rotation=True)
        if readout not in READOUTS:
            raise ValueError(f'readout must be one of {READOUTS}, not {readout!r}')
        self.readout = readout
        # mask_anchor (UNIFIED_MASK_ANCHOR): the depth anchor from LingBot's full-resolution depth
        # inside the object's predicted mask (mask_log_anchor) for tracker objects ('tracker') or also detector
        # queries ('all', SAM3.1 seg-head masks); the 72x72 patch anchor stays the fallback.
        if mask_anchor not in MASK_ANCHORS:
            raise ValueError(f'mask_anchor must be one of {MASK_ANCHORS}, not {mask_anchor!r}')
        if (head_opts or {}).get('mask_cond', 'off') != 'off' and readout != 'boxer':
            raise ValueError('mask_cond needs readout=boxer')
        if mask_anchor != 'off' and (readout != 'boxer' or not (head_opts or {}).get('depth_anchor')):
            raise ValueError('mask_anchor needs readout=boxer with depth_anchor')
        self.mask_anchor = mask_anchor
        self.readout3d = None
        if readout == 'boxer':
            # User 2026-10-18: LingBot (encode, FPN fusion, own losses) unchanged, but the per-object 3D readout is
            # s2_v1's Boxer lift (UnifiedLift3D: SAM3.1 trunk + 72x72 patch depth + Plücker rays, the object's 2D
            # box as query, depth tokens / box-depth query). Its patch depth is LingBot's metric depth map.
            if box_query:
                raise ValueError('readout=boxer: box_query is not wired for the Boxer readout (it has its own box query)')
            from .lift3d import UnifiedLift3D
            # head_opts: the unified-head switches of UnifiedLift3D (depth_anchor, source_pool, ...)
            self.readout3d = UnifiedLift3D(box_coder=self.box_coder, depth_tokens=readout_depth_tokens,
                                           depth_query=readout_depth_query, token_depth=readout_token_depth,
                                           **(head_opts or {}))
            object.__setattr__(self, 'head', self.readout3d.head)     # not registered twice (state dict / DDP)
            # readout_latents: LingBot's latents also reach the Boxer readout - LayerNorm ->
            # bilinear to the trunk grid -> zero-init Linear, added to its input tokens (the FPN fusion only feeds
            # the 2D detector). Zero-init: starts as the plain Boxer readout.
            self.latent2emb = None
            if readout_latents:
                self.latent2emb = nn.Sequential(nn.LayerNorm(256), nn.Linear(256, self.readout3d.boxer.dim))
                nn.init.zeros_(self.latent2emb[1].weight)
                nn.init.zeros_(self.latent2emb[1].bias)
        else:
            # Branch 0 of WildDet3D's 7-branch head (the others were never trained).
            self.head = Det3DHead(embed_dims=256, num_decoder_layer=1, as_two_stage=False, box_coder=self.box_coder,
                                  use_camera_prompt=True, use_depth_prompt=True, depth_latent_dim=256)
            self.token2emb = nn.ModuleDict({'tracker': nn.Linear(256, 256)})
            with torch.no_grad():
                self.token2emb['tracker'].weight.copy_(torch.eye(256))
                self.token2emb['tracker'].bias.zero_()
        # box_query: each per-object query also gets MLP(normalised 2D box, Fourier of it, box depth statistics of
        # LingBot's depth map as in UnifiedLift3D's depth_query), zero-initialised, added before the prompts.
        # Head branch 0 otherwise never sees where the object is (the Boxer lift has query2emb(box) for that).
        self.box2emb = None
        if box_query:
            from .lift3d import _depth_mlp, FOURIER
            self.box2emb = _depth_mlp(4 + 8 * len(FOURIER) + 6 + 4 * len(FOURIER), 256)
        self.memory_position = memory_position
        self.depth_policy = tuple(float(p) for p in depth_policy)
        self.mask_ratio_range = tuple(float(r) for r in mask_ratio_range)
        self.mask_style = os.environ.get('UNIFIED_LINGBOT_MASK', 'random')
        if self.mask_style not in ('random', 'sensor'):
            raise ValueError(f'UNIFIED_LINGBOT_MASK must be random or sensor, not {self.mask_style!r}')
        self.lingbot_fp32 = bool(lingbot_fp32)
        self.mem3d = None
        if memory3d not in (None, 'off'):
            from .memory3d import Memory3D
            # readout 'boxer' (2026-10-22, v3): the memory is read by the Boxer query (768-d) before its image
            # cross-attention and written from the Boxer encoding (tokens + 72x72 patch depth), as in UnifiedLift3D
            dim = self.readout3d.boxer.dim if self.readout3d is not None else 256
            self.mem3d = Memory3D(memory3d, dim=dim, token_dim=256)

    # ------------------------------------------------------------------ state
    def train(self, mode=True):
        super().train(mode)
        if not self.lingbot_train:
            self.backend.eval()      # frozen: no train-mode behaviour (WildDet3D's backend dropout policy
        return self                  # is applied by `apply_depth_policy`)

    def pop_geom_losses(self):
        """LingBot's losses of the ``encode`` calls since the last pop, averaged over calls (WildDet3D's
        ``geom_losses``: depth_l1, depth_silog, affine_*, edge, mask_bce, camera_ray), or None."""
        calls, self._geom_losses = self._geom_losses, []
        if not calls:
            return None
        # A call without GT depth has the camera loss only: its depth terms count as 0 (WildDet3D's batch mean).
        # Every key is always present, so all ranks log the same metric names.
        zero = calls[0]['camera_ray'] * 0
        return {k: sum(c.get(k, zero) for c in calls) / len(calls) for k in GEOM_LOSS_KEYS}

    def zero_anchor(self):
        """A zero that reaches a parameter trained on every task (DDP backward edge)."""
        if self.readout3d is not None:
            z = self.readout3d.token2emb['tracker'].weight.reshape(-1)[0] * 0
        else:
            z = self.token2emb['tracker'].weight.reshape(-1)[0] * 0
        if self.tracker_fusion is not None:      # unused when a batch has no tracker frame
            z = z + sum(p.reshape(-1)[0] * 0 for p in self.tracker_fusion.parameters())
        if self.track3d is not None:             # unused on frames without a camera / depth
            z = z + sum(p.reshape(-1)[0] * 0 for p in self.track3d.parameters())
        return z

    # ------------------------------------------------------------------ depth input
    def apply_depth_policy(self, depth, generator, *, shared=False, padding=None, no_mono=False):
        """WildDet3D's train-time depth input: per sample (or once for all of ``depth`` with ``shared``,
        one video clip) monocular (all zero) with p_mono, patch-masked with p_masked, else as is.
        depth [B,1,H,W] metres (0 = none) or None. ``mask_style`` 'sensor' (UNIFIED_LINGBOT_MASK=sensor):
        LingBot's own masking (missing-depth patches first, `_sensor_keep_mask`; per frame, one ratio per clip)
        instead of WildDet3D's uniformly random patches; padding per image [L,R,T,B] or None. ``no_mono``: never
        the monocular input (masked / as is in the policy's own ratio, e.g. Kubric's randomly rescaled objects)."""
        if depth is None:
            return None
        p_mono, p_masked = self.depth_policy
        if no_mono:
            p_mono, p_masked = 0., p_masked / max(1. - p_mono, 1e-6)
        hw = tuple(depth.shape[-2:])
        padding = _per_image_padding(padding, len(depth))
        u = torch.rand(1 if shared else len(depth), generator=generator)
        out = []
        for i in range(len(depth)):
            ui = float(u[0 if shared else i])
            if ui < p_mono:
                out.append(torch.zeros_like(depth[i]))
            elif ui < p_mono + p_masked:
                if self.mask_style == 'sensor':
                    if not shared or i == 0:
                        lo, hi = self.mask_ratio_range
                        ratio = lo + (hi - lo) * float(torch.rand((), generator=generator))
                    keep = _sensor_keep_mask(depth[i], generator, ratio, 14, None if padding is None else padding[i])
                elif not shared or i == 0:      # a clip hides the same patches in every frame
                    keep = _keep_mask(hw, generator, self.mask_ratio_range, 14, depth.device)
                out.append(depth[i] * keep)
            else:
                out.append(depth[i])
        return torch.stack(out)

    # ------------------------------------------------------------------ encode
    def encode(self, images, depth, intrinsics, image_hw, padding=None, depth_target=None, train_frames=None):
        """images [B,3,H,W] ImageNet-normalised; depth [B,1,H,W] metres (0 / None = monocular);
        K [B,3,3] in the padded frame; padding per image [L,R,T,B] or None. Training with lingbot_train:
        ``depth`` is the policy-applied input and ``depth_target`` [B,1,H,W] the GT depth of LingBot's losses
        (collected for ``pop_geom_losses``). ``train_frames`` k: only k random images (a clip's frames; those
        with GT depth first) run LingBot's training forward, the others its no-grad forward (memory: a clip's
        frames all keeping LingBot's activations does not fit)."""
        padding = _per_image_padding(padding, len(images))
        clean = lambda d: torch.where(torch.isfinite(d) & (d > 0), d.float(), torch.zeros_like(d, dtype=torch.float32))
        if self.training and self.lingbot_train:
            depth = None if depth is None else clean(depth)
            depth_target = None if depth_target is None else clean(depth_target)
            if train_frames and len(images) > train_frames:
                geom = self._forward_train_subset(images, depth, depth_target, intrinsics, image_hw, padding,
                                                  int(train_frames))
            else:
                geom = self._forward_train(images, depth, depth_target, intrinsics, image_hw, padding)
            self._geom_losses.append(dict(geom['losses']))
        else:
            if depth is not None:
                depth = clean(depth)
                if not bool((depth > 0).any()):
                    depth = None
            with torch.no_grad(), torch.autocast(images.device.type, enabled=not self.lingbot_fp32):
                geom = self.backend.forward_test(images.float() if self.lingbot_fp32 else images, None,
                                                 intrinsics.float(), tuple(image_hw), depth_gt=depth, padding=padding)
        latents = geom['depth_latents'].float()
        hw = tuple(geom['aux']['depth_latents_hw'])
        grid_depth = pool_to_grid(geom['depth_map'].float(), hw)
        if self.readout3d is not None:
            depth_map = geom['depth_map'].detach().float()
            if padding is not None and any(p is not None for p in padding):
                H, W = depth_map.shape[-2:]
                keep = torch.zeros_like(depth_map, dtype=torch.bool)
                for i, pad in enumerate(padding):
                    l, r, t, b = (0, 0, 0, 0) if pad is None else (int(v) for v in pad)
                    keep[i, :, t:H - b, l:W - r] = True
                depth_map = torch.where(keep, depth_map, torch.zeros_like(depth_map))
            return DepthEncoding(latents, grid_depth, None, hw, depth_map=depth_map)
        rays = self.head.get_camera_embeddings(geom['ray_intrinsics'].float(), geom['ray_image_hw'],
                                               geom['ray_downsample']).float()
        if rays.shape[1] != latents.shape[1]:
            raise ValueError(f'ray grid {rays.shape[1]} != depth latent grid {latents.shape[1]}')
        return DepthEncoding(latents, grid_depth, rays, hw)

    def readout_encode(self, encoding, trunk, intrinsics, image_hw):
        """readout 'boxer': the Boxer lift's encoding of the SAM3.1 trunk [B,C,fh,fw] with LingBot's depth map
        pooled to the trunk grid (valid-pixel mean; cells without depth, e.g. the centre pad, = -1). Otherwise
        the encoding unchanged."""
        if self.readout3d is None:
            return encoding
        patch = pool_to_grid(encoding.depth_map, tuple(trunk.shape[-2:]))
        patch = torch.where(patch > 0, patch, torch.full_like(patch, -1.))
        extra = None
        if self.latent2emb is not None:
            B, N, C = encoding.tokens.shape
            lat = self.latent2emb[0](encoding.tokens.to(self.latent2emb[0].weight.dtype))
            lat = lat.transpose(1, 2).reshape(B, C, *encoding.hw)
            lat = F.interpolate(lat, size=tuple(trunk.shape[-2:]), mode='bilinear', align_corners=False)
            extra = self.latent2emb[1](lat.flatten(2).transpose(1, 2))
        readout = self.readout3d.encode(trunk, patch, intrinsics.float(), tuple(image_hw), extra_tokens=extra)
        if self.readout3d.ctx3d is not None:      # v4 point clouds read the full-resolution depth map
            readout = readout._replace(depth_map=encoding.depth_map)
        return encoding._replace(readout=readout)

    def _forward_train(self, images, depth, target, intrinsics, image_hw, padding):
        """WildDet3D's LingBot training forward (losses on ``target``) with OUR depth input: the backend draws
        its own input policy from the GT, so its input preparation is replaced by ``depth`` (the policy already
        applied by ``apply_depth_policy``, shared per clip in S2), cropped like the backend crops the GT."""
        _moge_losses()
        B, (H, W) = len(images), tuple(image_hw)
        if target is None:      # nothing to supervise the depth with: LingBot sees no depth (camera loss only)
            depth = None
        inputs = [] if depth is None else [depth]   # batched path (no padding): one call with the whole batch
        if depth is not None and self.backend._has_valid_padding(padding):
            inputs = []
            for i in range(B):
                l, r, t, b = (0, 0, 0, 0) if padding[i] is None else (int(v) for v in padding[i])
                inputs.append(depth[i:i+1, :, t:H - b, l:W - r])
        it = iter(inputs)

        def prepare(dgt, dm, n, h, w, device):
            if dgt is None:
                return None
            x = next(it)
            if x.shape[0] != n or tuple(x.shape[-2:]) != (h, w):
                raise ValueError(f'depth input {tuple(x.shape)} does not match the cropped GT ({n}, {h}, {w})')
            return x

        self.backend._prepare_depth_input = prepare
        try:
            with torch.autocast(images.device.type, enabled=not self.lingbot_fp32):
                geom = self.backend.forward_train(images.float() if self.lingbot_fp32 else images, None,
                                                  intrinsics.float(), (H, W), depth_gt=target, depth_mask=None,
                                                  padding=padding)
        finally:
            del self.backend._prepare_depth_input
        if next(it, None) is not None:
            raise ValueError('unused depth inputs: the backend took a different path than expected')
        # DDP: every trainable LingBot tensor gets a gradient edge, also when no depth loss applies
        anchor = sum(p.reshape(-1)[0] * 0 for p in self.backend.parameters() if p.requires_grad)
        geom['losses']['camera_ray'] = geom['losses']['camera_ray'] + anchor
        return geom

    def _forward_train_subset(self, images, depth, target, intrinsics, image_hw, padding, k):
        """Training forward on k images (random, preferring those with GT depth), no-grad forward on the rest;
        outputs merged in the original order (the latents are detached either way)."""
        B = len(images)
        score = torch.rand(B)
        if target is not None:
            score = score + (target.flatten(1) > 0).any(1).float().cpu()    # frames with GT depth first
        order = torch.argsort(score, descending=True)
        train_idx, rest_idx = order[:k].sort().values.tolist(), order[k:].sort().values.tolist()
        pick = lambda x, idx: None if x is None else x[idx]
        pad = lambda idx: None if padding is None else [padding[i] for i in idx]
        geom = self._forward_train(images[train_idx], pick(depth, train_idx), pick(target, train_idx),
                                   intrinsics[train_idx], image_hw, pad(train_idx))
        rest_depth = pick(depth, rest_idx)
        if rest_depth is not None and not bool((rest_depth > 0).any()):
            rest_depth = None
        with torch.no_grad(), torch.autocast(images.device.type, enabled=not self.lingbot_fp32):
            rest = self.backend.forward_test(images[rest_idx].float() if self.lingbot_fp32 else images[rest_idx],
                                             None, intrinsics[rest_idx].float(), tuple(image_hw),
                                             depth_gt=rest_depth, padding=pad(rest_idx))
        for key in ('ray_image_hw', 'ray_downsample'):
            if geom[key] != rest[key]:
                raise ValueError(f'train / no-grad LingBot outputs differ in {key}')
        if tuple(geom['aux']['depth_latents_hw']) != tuple(rest['aux']['depth_latents_hw']):
            raise ValueError('train / no-grad LingBot latent grids differ')
        out = dict(geom)
        for key in ('depth_map', 'depth_latents', 'ray_intrinsics'):
            a, b = geom[key], rest[key]
            merged = a.new_empty((B, *a.shape[1:]))
            merged[train_idx], merged[rest_idx] = a, b.to(a.dtype)
            out[key] = merged
        return out

    def fuse(self, fpn, encoding):
        """Early fusion of the depth latents into every level of the detector FPN (a new list); the FPN itself
        without detector_fusion."""
        if self.fusion is None:
            return fpn
        is_list = isinstance(fpn, (list, tuple))
        fused = self.fusion(visual_feats=list(fpn) if is_list else [fpn], depth_latents=encoding.tokens,
                            depth_latents_hw=encoding.hw)
        return fused if is_list else fused[0]

    def fuse_tracker(self, fpn, encoding, index):
        """Tracker-neck fusion of image ``index``: fpn levels [[1,256,h,w], ...] + its LingBot latents."""
        return self.tracker_fusion(visual_feats=list(fpn), depth_latents=encoding.tokens[index:index + 1],
                                   depth_latents_hw=encoding.hw)

    def attach_tracker_fusion(self, features, encoding):
        """With tracker_fusion: ``features.tracker_features(i)`` returns the fused necks of image i
        (``features`` a SharedFeatures, ``encoding`` this batch's / clip's DepthEncoding). No-op otherwise."""
        if self.tracker_fusion is not None:
            features.tracker_fuse = lambda fpn, index: self.fuse_tracker(fpn, encoding, index)
        return features

    # ------------------------------------------------------------------ 3D readout
    def detect(self, encoding, img_ids, queries):
        """Detector queries [N,S,256] of prompts on images img_ids [N] -> regression [N,S,R], quality [N,S,1]."""
        if self.readout3d is not None:
            raise RuntimeError('readout=boxer reads detector queries per box through lift()')
        reg, conf = self.head(hidden_states=queries[None], ray_embeddings=encoding.rays[img_ids],
                              depth_latents=encoding.tokens[img_ids])
        return reg[0], conf[0]

    def _prompts(self, h, encoding, b):
        head = self.head
        rays = head.project_rays[0](encoding.rays[b:b+1].to(h.dtype))
        h = head.prompt_camera[0](h, rays, rays)
        lat = head.project_depth[0](encoding.tokens[b:b+1].to(h.dtype))
        return head.prompt_depth[0](h, lat, lat)

    @staticmethod
    def _box_features(encoding, image_index, boxes_xyxy_px, image_hw):
        from wilddet3d.head.boxer_lift import boxer_query_tokens
        from .lift3d import FOURIER, _fourier, box_depth_stats
        with torch.no_grad():
            boxes = boxes_xyxy_px.detach().float()
            q = boxer_query_tokens(boxes, image_hw)                                      # [Q,4] in [0,1]
            stats = box_depth_stats(encoding.depth.float(), image_index, boxes, image_hw)  # [Q,6]
            logs = stats[:, [0, 3]]
            return torch.cat([q, _fourier(q * 2 - 1), stats,
                              _fourier(logs) * stats[:, [1, 1, 4, 4]].repeat(1, len(FOURIER))], -1)

    def uses_mask_anchor(self, source):
        return self.mask_anchor == 'all' or (self.mask_anchor == 'tracker' and source == 'tracker')

    def wants_masks(self, source):
        """Whether lift() reads the objects' predicted masks for ``source`` (mask anchor or mask condition)."""
        cond = self.readout3d is not None and (self.readout3d.mask_cond != 'off' or self.readout3d.wants_masks(source))
        return cond or self.uses_mask_anchor(source)

    def lift(self, encoding, image_index, boxes_xyxy_px, tokens, image_hw, source, memory=None,
             return_features=False, masks=None, context=None):
        """Per-object 3D readout through head branch 0 (``UnifiedLift3D.lift`` signature).

        Objects of one image are one query set (they attend to each other in the prompt layers' self
        attention, as WildDet3D's detector queries do). ``memory`` (callable [Q,256] -> [Q,256], the
        tracker's 3D memory read) is applied after the depth prompt or before the camera prompt
        (``memory_position``). ``boxes_xyxy_px`` is only read by ``box_query`` (the anchor enters through the decoding).
        ``masks`` [Q,h,w] (logits or bool): the objects' predicted masks for the full-resolution mask anchor.
        ``context``: a tracked frame's Context3DStep (readout 'boxer' with the v4 3D context)."""
        if source not in ('detector', 'tracker'):
            raise ValueError(f'unknown token source {source!r}')
        if self.readout3d is not None:
            if encoding.readout is None:
                raise ValueError('readout=boxer needs readout_encode() before lift()')
            anchor = None
            if masks is not None and self.uses_mask_anchor(source) and encoding.depth_map is not None:
                anchor = mask_log_anchor(encoding.depth_map, image_index, masks)
            keep = self.readout3d.mask_cond != 'off' or self.readout3d.wants_masks(source)
            return self.readout3d.lift(encoding.readout, image_index, boxes_xyxy_px, tokens, image_hw, source,
                                       memory=memory, return_features=return_features, anchor=anchor,
                                       masks=masks if keep else None, context=context)
        if context is not None:
            raise ValueError('the v4 3D context exists only for the Boxer readout (readout=boxer)')
        q = tokens if source == 'detector' else self.token2emb['tracker'](tokens)
        if self.box2emb is not None and len(q):
            q = q + self.box2emb(self._box_features(encoding, image_index, boxes_xyxy_px, image_hw).to(q.dtype))
        if len(q) == 0:
            z = self.zero_anchor() + tokens.sum() * 0
            out = (z.new_zeros(0, self.box_coder.reg_dims) + z, z.new_zeros(0, 1) + z)
            return out + ((z.new_zeros(0, 256) + z,) if return_features else ())
        if memory is not None and self.memory_position == 'before':
            q = memory(q)
        h = torch.empty_like(q)
        for b in torch.unique(image_index).tolist():
            sel = image_index == b
            h[sel] = self._prompts(q[sel][None], encoding, int(b))[0]
        if memory is not None and self.memory_position == 'after':
            h = memory(h)
        reg, conf = self.head.reg_branches[0](h), self.head.conf_branches[0](h)
        return (reg, conf) + ((h,) if return_features else ())


def wilddet3d_depth_state(path=WILDDET3D_CKPT, *, fusion=True):
    """The WildDet3D checkpoint's depth tensors renamed to LingbotLift keys (no 'lift.' prefix):
    geometry_backend.* -> backend.*, bbox3d_head.<branch 0> -> head.<0>, early_depth_fusion.* -> fusion.*"""
    state = torch.load(str(path), map_location='cpu', weights_only=False)
    state = state.get('state_dict', state)
    state = {(k[len('model.'):] if k.startswith('model.') else k): v for k, v in state.items()}
    out = {}
    for k, v in state.items():
        if k.startswith('geometry_backend.'):
            out['backend.' + k[len('geometry_backend.'):]] = v
        elif k.startswith('early_depth_fusion.') and fusion:
            out['fusion.' + k[len('early_depth_fusion.'):]] = v
        elif k.startswith('bbox3d_head.'):
            parts = k.split('.')
            # branch lists: reg_branches / conf_branches / project_rays / prompt_camera / project_depth / prompt_depth
            if len(parts) > 2 and parts[2].isdigit():
                if parts[2] != '0':
                    continue
            out['head.' + k[len('bbox3d_head.'):]] = v
    return out


def load_wilddet3d_depth(lift, path=WILDDET3D_CKPT, *, fusion_init='zero'):
    """Load LingBot (all), head branch 0 and, with fusion_init='wilddet3d', the fusion layer.
    Strict over the loaded modules: every backend / head tensor must come from the checkpoint."""
    if fusion_init not in ('zero', 'wilddet3d'):
        raise ValueError("fusion_init must be 'zero' or 'wilddet3d'")
    if fusion_init == 'wilddet3d' and lift.fusion is None:
        raise ValueError("fusion_init='wilddet3d' needs detector_fusion")
    state = wilddet3d_depth_state(path, fusion=fusion_init == 'wilddet3d')
    own = lift.state_dict()
    bad = [k for k, v in state.items() if k not in own or own[k].shape != v.shape]
    if bad:
        raise ValueError(f'WildDet3D depth tensors without a LingbotLift target: {bad[:5]} ({len(bad)})')
    expected = [k for k in own if k.startswith(('backend.', 'head.'))
                or (fusion_init == 'wilddet3d' and k.startswith('fusion.'))]
    missing = [k for k in expected if k not in state]
    if missing:
        raise ValueError(f'WildDet3D checkpoint misses LingbotLift tensors: {missing[:5]} ({len(missing)})')
    lift.load_state_dict(state, strict=False)
    print(f'[LingbotLift] loaded {len(state)} WildDet3D tensors from {path} (fusion: {fusion_init})', flush=True)
    return state
