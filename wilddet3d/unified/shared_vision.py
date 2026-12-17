"""One SAM3.1 ViT pass shared by the detector and the tracker.

SAM3.1 runs its detector and tracker on one tri-neck vision backbone
(`Sam3TriViTDetNeck`: ViT trunk + detector / interactive / propagation necks; see
`build_sam3_multiplex_video_predictor`, where the tracker's own backbone is deleted
and the detector's is used). Here the tracker's `TriHeadVisionOnly` is the single
owner of the trunk and necks. `SharedVision.encode` runs it once per batch and
returns:

- `detector`: the dict `Sam3Image.forward_grounding` reads (`backbone_fpn` /
  `vision_pos_enc` as plain tensors, like the detector's own dual neck with its
  4th level scalped);
- `tracker(i)`: image i in the format `tracker.forward_image` returns (fresh
  NestedTensors per call, because the tracker overwrites `.tensors` in place with
  its high-resolution projections);
- `trunk`: the last ViT trunk map [B, 1024, 72, 72], the Boxer image features.
"""
from __future__ import annotations

from contextlib import contextmanager

import torch
from torch import nn


def _copy_neck(out):
    from sam3.model.data_misc import NestedTensor
    return dict(out, backbone_fpn=[NestedTensor(x.tensors, x.mask) for x in out['backbone_fpn']],
                vision_pos_enc=list(out['vision_pos_enc']))


class _Replay(nn.Module):
    """Stand-in backbone returning precomputed features exactly once."""

    def __init__(self, output):
        super().__init__()
        self.output = output

    def forward_image(self, samples, **need):
        out = self.output
        if out is None:
            raise RuntimeError('replayed backbone features were already consumed')
        self.output = None
        return out


class SharedVision(nn.Module):
    def __init__(self, tracker):
        super().__init__()
        backbone = tracker.backbone
        if type(backbone).__name__ != 'TriHeadVisionOnly' or backbone.scalp != 0:
            raise ValueError('expected the SAM3.1 tri-neck vision backbone with scalp=0')
        # Reference only (not a registered child): the tracker is owned by the tracker branch, so
        # each parameter has exactly one name (optimizer groups, checkpoints, DDP).
        object.__setattr__(self, 'tracker', tracker)
        self._trunk = None
        backbone.vision_backbone.trunk.register_forward_hook(self._keep_trunk)

    @property
    def trunk(self):
        return self.tracker.backbone.vision_backbone.trunk

    def _keep_trunk(self, module, args, output):
        last = output[-1]
        if getattr(last, 'mask', None) is not None:
            raise RuntimeError('expected a ViT trunk without padding mask')
        self._trunk = getattr(last, 'tensors', last)

    def encode(self, images, *, detector=True, lazy_necks=False):
        """images: [B,3,1008,1008] in SAM normalization. ``detector=False`` skips the detector neck
        (video tracking reads only the trunk and the tracker necks). ``lazy_necks``: the tracker necks
        (interactive / propagation) are not run here but per image in ``tracker_features`` from the kept trunk
        (UNIFIED_LAZY_NECKS=1, memory only: inside the per-frame step checkpoint they are recomputed in the
        backward instead of all frames' neck outputs being held for the whole clip; same operations)."""
        from sam3.model.data_misc import NestedTensor
        self._trunk = None
        out = self.tracker.backbone.forward_image(NestedTensor(images, None), need_sam3_out=detector,
                                                  need_interactive_out=not lazy_necks,
                                                  need_propagation_out=not lazy_necks)
        trunk, self._trunk = self._trunk, None
        if trunk is None:
            raise RuntimeError('ViT trunk output was not captured')
        det = None
        if detector:
            det = dict(vision_features=out['vision_features'], vision_pos_enc=list(out['vision_pos_enc']),
                       backbone_fpn=[x.tensors for x in out['backbone_fpn']], sam2_backbone_out=None)
        return SharedFeatures(self.tracker, images, None if lazy_necks else out, det, trunk)


class SharedFeatures:
    def __init__(self, tracker, images, raw, detector, trunk):
        self._tracker, self.images, self._raw = tracker, images, raw
        self.detector, self.trunk = detector, trunk
        # Optional depth fusion of the tracker necks: callable (fpn [[1,C,h,w], ...], image index) -> fused fpn,
        # applied to the raw interactive / propagation neck levels of each image before the tracker's own
        # high-resolution projections (LingbotLift.attach_tracker_fusion).
        self.tracker_fuse = None

    def tracker_features(self, index):
        """Tracker `_prepare_backbone_features` output for image `index` (prompt frame)."""
        from sam3.model.data_misc import NestedTensor
        sl = slice(index, index+1)
        fuse = self.tracker_fuse
        if self._raw is not None:
            raw, pk = self._raw, sl
        else:                        # lazy necks: computed now for this image only
            raw, pk = self._necks(sl), slice(0, 1)

        def pick(out):
            fpn = [x.tensors[pk] for x in out['backbone_fpn']]
            if fuse is not None:
                fpn = fuse(fpn, index)
            return dict(vision_features=fpn[-1] if fuse is not None else out['vision_features'][pk],
                        vision_mask=None if out.get('vision_mask') is None else out['vision_mask'][pk],
                        vision_pos_enc=[p[pk] for p in out['vision_pos_enc']],
                        backbone_fpn=[NestedTensor(t, None if x.mask is None else x.mask[pk])
                                      for t, x in zip(fpn, out['backbone_fpn'])])
        replay = dict(interactive=pick(raw['interactive']), sam2_backbone_out=pick(raw['sam2_backbone_out']))
        with _replaced_backbone(self._tracker, _Replay(replay)):
            out = self._tracker.forward_image(NestedTensor(self.images[sl], None), need_interactive_out=True,
                                              need_propagation_out=True)
        return self._tracker._prepare_backbone_features(out)

    def _necks(self, sl):
        """The interactive / propagation necks of the trunk images ``sl``, in ``forward_image``'s output format:
        the same loop as ``Sam3TriViTDetNeck.forward`` (scalp 0) on the kept trunk instead of a new ViT pass."""
        from sam3.model.data_misc import NestedTensor
        neck = self._tracker.backbone.vision_backbone
        x = self.trunk[sl]
        out = {}
        for key, convs in (('interactive', neck.interactive_convs), ('sam2_backbone_out', neck.propagation_convs)):
            fpn, pos = [], []
            for conv in convs:
                t = conv(x)
                fpn.append(NestedTensor(t, None))
                pos.append(neck.position_encoding(t).to(t.dtype))
            out[key] = dict(vision_features=fpn[-1].tensors, vision_mask=None, vision_pos_enc=pos, backbone_fpn=fpn)
        return out


@contextmanager
def _replaced_backbone(tracker, replay):
    original = tracker.backbone
    tracker.backbone = replay
    try:
        yield
    finally:
        tracker.backbone = original
