"""WildTrack3D inference: load a checkpoint, then track box-prompted objects through a video in 3D.

    from wilddet3d.tracker import WildTrack3D, default_intrinsics, read_video
    model = WildTrack3D.from_checkpoint('ckpt/wildtrack3d.ckpt')
    frames = read_video('video.mp4', fps=2)
    results = model.track(frames, boxes, default_intrinsics(*frames[0].shape[:2]))

The model is built from the switches in the environment (``source configs/final/wildtrack3d.env.sh``); the checkpoint
provides the weights. Same inference path as the benchmark evaluation: one encode and one causal step per frame.
"""
from __future__ import annotations

import os

import numpy as np
import torch

from wilddet3d.wt3d import boxes as box_ops
from wilddet3d.wt3d.model_inputs import FrameGeometry


def default_intrinsics(height, width, hfov_deg=60.):
    """Pinhole intrinsics [3,3] for an unknown camera: principal point at the centre, focal from the horizontal FOV."""
    f = (width / 2) / np.tan(np.radians(hfov_deg) / 2)
    return np.array([[f, 0, width / 2], [0, f, height / 2], [0, 0, 1]], np.float64)


def read_video(path, fps=2., max_frames=None, return_fps=False):
    """RGB uint8 frames [H,W,3] of a video, subsampled to about ``fps`` (never above the source rate)."""
    import av
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        source_fps = float(stream.average_rate or stream.guessed_rate or 30)
        step = max(1, int(round(source_fps / float(fps))))
        frames = []
        for i, frame in enumerate(container.decode(stream)):
            if i % step == 0:
                frames.append(frame.to_ndarray(format='rgb24'))
                if max_frames is not None and len(frames) >= max_frames:
                    break
    if not frames:
        raise ValueError('could not decode any frame')
    return (frames, source_fps / step) if return_fps else frames


def draw_tracks(frames, results, K, labels=None, show_masks=True, show_depth=False, threshold=0.5):
    """Frames with the tracked masks and projected 3D boxes drawn on them (``results`` from ``WildTrack3D.track``).

    labels: one name per object (default: none); show_depth: inset of the model's depth map; objects whose presence
    score is below ``threshold`` are listed as not visible."""
    import cv2
    from wilddet3d.eval.track3d.visualize import draw_box3d, put_text, track_color
    labels = list(labels) if labels is not None else [''] * len(results[0]['score'])
    out = []
    for frame, r in zip(frames, results):
        img = frame.copy()
        H, W = img.shape[:2]
        thick = max(2, int(round(max(H, W)/500)))
        for i, label in enumerate(labels):
            color = track_color(i + 1)
            present = r['score'][i] >= threshold
            if show_masks and present and r['masks'] is not None:
                m = r['masks'][i]
                img[m] = (0.55*img[m] + 0.45*np.asarray(color)).astype(np.uint8)
            if present and r['center'] is not None and np.isfinite(r['center'][i]).all() and r['center'][i][2] > 0.05:
                draw_box3d(img, r['center'][i], r['dims'][i], r['R'][i], K, color, thickness=thick)
                uv = box_ops.project(K, r['center'][i][None])[0]
                w_, h_, l_ = r['dims'][i]
                put_text(img, f'{i + 1}:{label} z={r["center"][i][2]:.2f}m {w_:.2f}x{h_:.2f}x{l_:.2f}',
                         (uv[0] - 40, uv[1]), color)
            elif not present:
                put_text(img, f'{i + 1}:{label} (not visible)', (10, 30 + 30*i), color)
        if show_depth and r.get('depth') is not None:
            d = cv2.resize(r['depth'], (W//3, H//3), interpolation=cv2.INTER_NEAREST)
            v = d[d > 0]
            lo, hi = (np.percentile(v, 2), np.percentile(v, 98)) if len(v) else (0, 1)
            col = cv2.applyColorMap((255*(1 - np.clip((d - lo)/max(hi - lo, 1e-6), 0, 1))).astype(np.uint8),
                                    cv2.COLORMAP_TURBO)[..., ::-1]
            img[-col.shape[0]:, -col.shape[1]:] = col
        out.append(img)
    return out


def write_video(path, frames, fps):
    import av
    with av.open(str(path), 'w') as container:
        stream = container.add_stream('libx264', rate=max(1, int(round(fps))))
        h, w = frames[0].shape[:2]
        stream.width, stream.height, stream.pix_fmt = w - w % 2, h - h % 2, 'yuv420p'
        stream.options = {'crf': '20'}
        for f in frames:
            container.mux(stream.encode(av.VideoFrame.from_ndarray(np.ascontiguousarray(f[:h - h % 2, :w - w % 2]))))
        container.mux(stream.encode())


def _masks_to_original(logits, spec):
    """[n,1,h,w] mask logits of the padded model input -> [n,H,W] bool masks in original pixels."""
    size = spec['image_size']
    m = torch.nn.functional.interpolate(logits.float(), size=(size, size), mode='bilinear', align_corners=False)[:, 0]
    left, _, top, _ = spec['padding']
    rh, rw = spec['resized_hw']
    m = m[:, top:top + rh, left:left + rw]
    m = torch.nn.functional.interpolate(m[:, None], size=tuple(spec['source_hw']), mode='bilinear', align_corners=False)[:, 0]
    return (m > 0).cpu().numpy()


class WildTrack3D:
    """A loaded WildTrack3D model. ``track`` runs it on a list of frames."""

    def __init__(self, stream, provenance=None):
        self.stream = stream                      # wilddet3d.unified.s2.UnifiedStream
        self.provenance = dict(provenance or {})

    @classmethod
    def from_checkpoint(cls, checkpoint):
        """Build the model from the environment switches and load ``checkpoint`` (a video-stage Lightning checkpoint)."""
        import tempfile
        from vis4d.config import copy_and_resolve_references, instantiate_classes
        # the training config also builds the model; give its run settings harmless single-GPU defaults
        os.environ.setdefault('UNIFIED_RUN', 'inference')
        os.environ.setdefault('UNIFIED_GPUS', '1')
        os.environ.setdefault('UNIFIED_WORK_DIR', os.path.join(tempfile.gettempdir(), 'wildtrack3d_inference'))
        state = torch.load(checkpoint, map_location='cpu', weights_only=False)
        weights = {k[len('model.'):]: v for k, v in state['state_dict'].items() if k.startswith('model.')}
        if any(k.startswith('lift.backend.') for k in weights):
            os.environ['UNIFIED_LATENT_ALIGN'] = str(int(weights.setdefault('lift.latent_align_flag', torch.tensor(0))))
        from configs.training.unified_s2 import get_config
        from wilddet3d.unified.s2 import UnifiedStream
        os.environ['WT3D_MODEL_ONLY'] = '1'     # architecture only: every weight comes from ``checkpoint``
        model = instantiate_classes(copy_and_resolve_references(get_config()).model)
        model.load_state_dict(weights, strict=True)
        model = model.model if hasattr(model, 'model') else model      # video-stage router -> the model itself
        provenance = dict(checkpoint=str(checkpoint), epoch=int(state.get('epoch', -1)) + 1,
                          global_step=int(state.get('global_step', 0)))
        return cls(UnifiedStream(model.cuda().eval()).eval(), provenance)

    @torch.no_grad()
    def detect(self, image, K=None, *, texts=None, boxes=None, points=None, prompt_text='object', depth=None,
               score_threshold=0.3):
        """3D grounding in one image with the same weights (the model's image branch, WildDet3D's interface).

        image: RGB uint8 array [H,W,3]; K: [3,3] intrinsics in pixels (None: focal = max(H, W), centred).
        One prompt type: ``texts`` (category names: every instance of each), ``boxes`` ([[x1,y1,x2,y2], ...] in
        pixels; ``prompt_text='geometric'`` lifts exactly these boxes, ``'visual'`` finds similar objects) or
        ``points`` ([[(x, y, label), ...], ...]). depth: optional [H,W] depth map in metres.
        Returns ``boxes2d`` [N,4] pixel xyxy, ``center`` [N,3], ``dims`` [N,3] = [W,H,L], ``R`` [N,3,3] (as in
        ``track``), ``scores`` [N], ``class_ids`` [N] (index into ``texts``), ``boxes3d`` [N,10] in the WildDet3D
        layout and the ``intrinsics`` used (both for ``wilddet3d.vis.visualize.draw_3d_boxes``).
        """
        from wilddet3d.inference import WildDet3DPredictor
        from wilddet3d.preprocessing import preprocess
        data = preprocess(np.asarray(image).astype(np.float32), None if K is None else np.asarray(K, np.float32), depth)
        predictor = WildDet3DPredictor(self.stream.model, score_threshold=score_threshold)
        extra = {} if depth is None else dict(depth_gt=data['depth_gt'].cuda(), depth_input=data['depth_input'].cuda(),
                                               depth_input_valid=data['depth_input_valid'].cuda())
        with torch.autocast('cuda', dtype=torch.bfloat16):
            out = predictor(images=data['images'].cuda(), intrinsics=data['intrinsics'].cuda()[None],
                            input_hw=[data['input_hw']], original_hw=[data['original_hw']], padding=[data['padding']],
                            input_texts=texts, input_boxes=boxes, input_points=points, prompt_text=prompt_text, **extra)
        boxes2d, boxes3d, scores, scores_2d, scores_3d, class_ids = (x[0].float().cpu().numpy() for x in out[:6])
        center, dims, R = box_ops.from_vis4d(boxes3d.reshape(-1, 10))
        return dict(boxes2d=boxes2d, center=center, dims=dims, R=R, scores=scores, scores_2d=scores_2d,
                    scores_3d=scores_3d, class_ids=class_ids.astype(int), boxes3d=boxes3d,
                    intrinsics=np.asarray(data['original_intrinsics'], np.float64).reshape(3, 3))

    @torch.no_grad()
    def track(self, frames, boxes, K, progress=None, fps=None, times=None):
        """Track the objects prompted on ``frames[0]``.

        frames: RGB uint8 arrays [H,W,3] in time order; boxes: [N,4] xyxy in pixels of ``frames[0]``; K: [3,3]
        intrinsics in pixels of the original frames; progress: optional ``f(fraction, desc=...)``; fps or times: the
        frames' rate or timestamps in seconds (used by a model trained with UNIFIED_MEM3D_TIME=seconds).
        Returns one dict per frame: ``score`` [N] presence, ``masks`` [N,H,W] bool, ``center`` [N,3] metres in the
        OpenCV camera frame, ``dims`` [N,3] = [W,H,L] metres, ``R`` [N,3,3] box-to-camera rotations, ``depth`` the
        model's metric depth map. Depth is monocular (no sensor depth input).
        """
        from PIL import Image
        from wilddet3d.data.clip_ops import prepare_clip_images
        from wilddet3d.data.patch_depth_cache import transform_intrinsics
        stream = self.stream
        height, width = frames[0].shape[:2]
        geometry = FrameGeometry((height, width))
        spec = geometry.spec
        size = spec['image_size']
        n = len(boxes)
        sx, sy = spec['scale_xy']
        left, _, top, _ = spec['padding']
        b = np.asarray(boxes, np.float64).reshape(n, 4)
        padded = np.stack([b[:, 0] * sx + left, b[:, 1] * sy + top, b[:, 2] * sx + left, b[:, 3] * sy + top], -1)
        initial = torch.from_numpy((padded / size).clip(0, 1).astype(np.float32)).cuda()
        Kp = torch.from_numpy(transform_intrinsics(np.asarray(K, np.float32), spec))[None].cuda()
        no_depth = torch.full((1, 1, 72, 72), -1., device='cuda')
        no_coverage = torch.zeros_like(no_depth)
        depth_full = torch.zeros(1, 1, size, size, device='cuda')        # no sensor depth: monocular depth
        state = stream.new_state(n, 'cuda', list(range(n)), num_frames=len(frames))
        results = []
        for t, frame in enumerate(frames):
            image = prepare_clip_images([Image.fromarray(frame)], geometry).cuda()
            with torch.autocast('cuda', dtype=torch.bfloat16):
                encoded = stream.encode(image, no_depth, no_coverage, Kp, spec, depth_full)
                out = stream.step(image, state, initial_boxes=initial if t == 0 else None, intrinsics=Kp,
                                  camera_valid=torch.tensor(True), preprocessing=spec, encoded=encoded, frame_index=0,
                                  time_s=None if times is None and fps is None else
                                  float(times[t]) if times is not None else t / float(fps))
            score = torch.sigmoid(out['object_score_logits'].float()).reshape(n).cpu().numpy()
            r = dict(score=np.ones(n) if t == 0 else score, masks=None, center=None, dims=None, R=None)
            if out.get('mask_logits') is not None:
                r['masks'] = _masks_to_original(out['mask_logits'].reshape(n, 1, *out['mask_logits'].shape[-2:]), spec)
            if out.get('head_executed') and 'boxes3d' in out:
                center, dims, R = box_ops.from_vis4d(out['boxes3d'].float().reshape(n, 10).cpu().numpy())
                r.update(center=center, dims=dims, R=R)
            depth_map = getattr(encoded[1], 'depth_map', None)
            if depth_map is not None:
                dm = depth_map.float()[0, 0] if depth_map.dim() == 4 else depth_map.float()[0]
                rh, rw = spec['resized_hw']
                r['depth'] = dm[top:top + rh, left:left + rw].cpu().numpy() if dm.shape[-1] == size else None
            results.append(r)
            if progress is not None:
                progress((t + 1) / len(frames), desc=f'frame {t + 1}/{len(frames)}')
        return results
