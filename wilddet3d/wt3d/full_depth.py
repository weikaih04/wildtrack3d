"""Full-resolution depth for WT3D-Video (``wt3d_full_depth_logu16_v1``), next to the 72x72 cache.

Stored at native resolution; the reader resizes into the model's 1008x1008 centre-pad input, so a
model can read the full map instead of the 72x72 valid-mean patches.

Layout: ``<full_root>/<dataset>/<split>/<video_id>/{meta.json, <source_frame_index>.png}``.

Encoding (one 16-bit grey PNG per frame): ``q = round(ln(clip(d, 0.01, 1000) / 0.01) / ln(1e5) * 65535)``,
``q = 0`` reserved for invalid (non-finite or d <= 0), valid pixels ``q >= 1``; max relative error
0.0088% (one step, 0.018%, at the 0.01 m floor).

Two spatial layouts (``meta.json`` ``layout``):

* ``original``: the converter's depth map registered to the original RGB pixels (``source_hw``), i.e.
  exactly the map ``depth.write_depth_cache`` pools into the 72x72 cache. ``kind`` picks the
  reader's resize: ``dense`` -> the nearest resize of depth and validity of ``pool_original_depth``
  (re-pooling the read map gives the 72x72 cache up to the quantisation); ``sparse`` (LiDAR) -> point
  splatting with the minimum depth per output pixel (``splat_resized``), which keeps the points
  nearest sampling drops (its pooled coverage is >= the nearest-sampled cache's).
  Written by ``write_full_depth`` / the ``depth.write_depth_cache`` tee (``capture_env``).
* ``vggt_saved``: SA-V VGGT-Omega depth in VGGT's own crop/resize pixel space, already in metres
  (FP16 x metric_scale once). The reader inverts the crop with the integer nearest rule of
  ``register_vggt_depth`` and then applies the dense resize.

``read_full_depth`` returns [T,1,1008,1008] FP32 metres in the RGB centre-pad geometry, 0 = invalid
(padding, no observation, or a frame without a stored map). Reader option: ``full_depth_root`` of
``WT3DClipDataset`` / ``frame_inputs`` / ``WT3DFramesAsImages`` / ``WildTrack3DRunner``.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np

FORMAT = 'wt3d_full_depth_logu16_v1'
D_MIN, D_MAX = 0.01, 1000.
_LOG_RANGE = math.log(D_MAX / D_MIN)
LAYOUTS = ('original', 'vggt_saved')
KINDS = ('dense', 'sparse')


def encode(depth):
    """FP32 metres [H, W] (NaN / <= 0 invalid) -> uint16 log code, 0 = invalid, valid >= 1."""
    d = np.asarray(depth, np.float64)
    valid = np.isfinite(d) & (d > 0)
    q = np.zeros(d.shape, np.uint16)
    x = np.log(np.clip(d[valid], D_MIN, D_MAX) / D_MIN) / _LOG_RANGE * 65535
    q[valid] = np.clip(np.rint(x), 1, 65535).astype(np.uint16)
    return q


def decode(q):
    """uint16 log code -> FP32 metres, 0 where invalid."""
    q = np.asarray(q)
    if q.dtype != np.uint16:
        raise ValueError(f'full depth PNG must be uint16, got {q.dtype}')
    d = (D_MIN * np.exp(q.astype(np.float64) / 65535 * _LOG_RANGE)).astype(np.float32)
    d[q == 0] = 0
    return d


def write_png(path, q):
    import cv2
    path = Path(path)
    tmp = path.with_name(f'.{path.name}.{os.getpid()}.tmp.png')
    if not cv2.imwrite(str(tmp), q, [cv2.IMWRITE_PNG_COMPRESSION, 6]):
        raise OSError(f'cannot write {path}')
    os.replace(tmp, path)


def read_png(path):
    import cv2
    q = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if q is None:
        raise OSError(f'cannot read {path}')
    return q


def aligned_resized(depth, spec):
    """Registered original-pixel FP32 map -> the resized (unpadded) centre-pad map, 0 = invalid.

    The same nearest resize of depth and validity as ``pool_original_depth``.
    """
    import torch
    from wilddet3d.data.native_preprocessing import align_original_plane
    original = torch.from_numpy(np.array(depth, np.float32, copy=True))[None, None]
    valid = torch.isfinite(original) & (original > 0)
    aligned = align_original_plane(torch.where(valid, original, 0), spec)
    valid = align_original_plane(valid.float(), spec).bool()
    rh, rw = spec['resized_hw']
    left, _, top, _ = spec['padding']
    out = torch.where(valid, aligned, 0)[0, 0, top:top+rh, left:left+rw]
    return out.numpy()


def splat_resized(depth, spec):
    """Sparse registered original-pixel map -> resized (unpadded) map by point splatting, 0 = invalid.

    Each valid pixel centre (r+0.5, c+0.5) lands in resized pixel floor(. * resized/original); the
    minimum depth per output pixel is kept. Nearest sampling would drop most LiDAR returns
    (Waymo 1920x1280 -> 1008x672 keeps ~28%); splatting keeps all but those sharing a pixel.
    """
    depth = np.asarray(depth, np.float32)
    h, w = depth.shape
    rh, rw = spec['resized_hw']
    rows, cols = np.nonzero(np.isfinite(depth) & (depth > 0))
    out = np.full(rh*rw, np.inf, np.float32)
    r = np.minimum(((rows+0.5)*rh/h).astype(np.int64), rh-1)
    c = np.minimum(((cols+0.5)*rw/w).astype(np.int64), rw-1)
    np.minimum.at(out, r*rw+c, depth[rows, cols])
    out[~np.isfinite(out)] = 0
    return out.reshape(rh, rw)


RESIZERS = {'dense': aligned_resized, 'sparse': splat_resized}


def write_meta(directory, meta):
    directory = Path(directory)
    tmp = directory/f'.meta.json.{os.getpid()}.tmp'
    tmp.write_text(json.dumps(meta, sort_keys=True))
    os.replace(tmp, directory/'meta.json')


def write_full_depth(directory, video_id, frames, depth_maps, source_hw, *, source, keep=None, kind='dense'):
    """Write ``original``-layout PNGs for ``frames`` (registered original-pixel FP32 maps).

    ``keep(frame) -> bool`` selects frames (default all); ``kind``: dense | sparse. Returns the meta dict.
    """
    tee = FullDepthTee(directory, video_id, frames, source_hw, source=source, keep=keep, kind=kind)
    for _ in tee.wrap(depth_maps):
        pass
    return tee.finish()


class FullDepthTee:
    """Write the kept frames' PNGs while the maps pass through; ``finish()`` writes ``meta.json``.

    A stale ``meta.json`` is removed first, so a store has a ``meta.json`` only after ``finish()``
    (``write_depth_cache`` calls it after its own cache is written). More maps than frames raise.
    """

    def __init__(self, directory, video_id, frames, source_hw, *, source, keep=None, kind='dense'):
        if kind not in KINDS:
            raise ValueError(f'unknown full-depth kind {kind!r}')
        self.source_hw = [int(source_hw[0]), int(source_hw[1])]
        self.directory, self.video_id, self.kind = Path(directory), video_id, kind
        self.frames, self.source, self.keep = [int(f) for f in frames], source, keep
        self.written, self.valid_fraction, self.count = [], [], 0
        self.directory.mkdir(parents=True, exist_ok=True)
        (self.directory/'meta.json').unlink(missing_ok=True)

    def wrap(self, depth_maps):
        for depth in depth_maps:
            if self.count >= len(self.frames):
                raise ValueError('more depth maps than frames')
            frame = self.frames[self.count]
            self.count += 1
            if self.keep is None or self.keep(frame):
                depth32 = np.asarray(depth, np.float32)
                if list(depth32.shape) != self.source_hw:
                    raise ValueError(f'depth map {depth32.shape} is not registered to RGB {self.source_hw}')
                q = encode(depth32)
                write_png(self.directory/f'{frame}.png', q)
                self.written.append(frame)
                self.valid_fraction.append(round(float((q > 0).mean()), 6))
            yield depth

    def finish(self):
        if self.count != len(self.frames):
            raise ValueError('one depth map per frame is required')
        meta = dict(format=FORMAT, video_id=self.video_id, layout='original', kind=self.kind,
                    units='camera_z_meters', encoding=dict(d_min=D_MIN, d_max=D_MAX, zero='invalid'),
                    source_hw=self.source_hw, frames=self.written, valid_fraction=self.valid_fraction,
                    source=self.source)
        write_meta(self.directory, meta)
        return meta


def capture_env(path, video_id, frames, depth_maps, source_hw, source):
    """Hook for ``depth.write_depth_cache``: tee the maps into full-depth PNGs when configured.

    Env: ``WT3D_FULL_DEPTH_WRITE`` (output root), ``WT3D_FULL_DEPTH_WRITE_FROM`` (the converter's WT3D root;
    the cache path ``wt3d_v1/<ds>/<split>/depth/<vid>.npz`` under it names the output directory
    ``<ROOT>/<ds>/<split>/<vid>``), ``WT3D_FULL_DEPTH_WRITE_STRIDE`` (keep frames with
    ``(f - first) % stride == 0``; default 1 = all), ``WT3D_FULL_DEPTH_WRITE_KIND`` (``dense``,
    default, or ``sparse`` for LiDAR). Returns (map iterable, finish callable or None).
    """
    root = os.environ.get('WT3D_FULL_DEPTH_WRITE')
    if not root:
        return depth_maps, None
    origin = os.environ.get('WT3D_FULL_DEPTH_WRITE_FROM')
    if not origin:
        raise ValueError('WT3D_FULL_DEPTH_WRITE needs WT3D_FULL_DEPTH_WRITE_FROM (the converter root)')
    rel = Path(path).resolve().relative_to(Path(origin).resolve())
    if len(rel.parts) != 5 or rel.parts[0] != 'wt3d_v1' or rel.parts[3] != 'depth':
        raise ValueError(f'unexpected depth cache path {rel}')
    stride = int(os.environ.get('WT3D_FULL_DEPTH_WRITE_STRIDE', '1'))
    if stride < 1:
        raise ValueError('WT3D_FULL_DEPTH_WRITE_STRIDE must be >= 1')
    first = int(frames[0])
    tee = FullDepthTee(Path(root)/rel.parts[1]/rel.parts[2]/video_id, video_id, frames, source_hw, source=source,
                       keep=lambda f: (f-first) % stride == 0,
                       kind=os.environ.get('WT3D_FULL_DEPTH_WRITE_KIND', 'dense'))
    return tee.wrap(depth_maps), tee.finish


def video_dir(full_root, dataset, split, video_id):
    return Path(full_root)/dataset/split/video_id


def read_meta(directory):
    path = Path(directory)/'meta.json'
    if not path.exists():
        return None
    meta = json.loads(path.read_text())
    if meta.get('format') != FORMAT or meta.get('layout') not in LAYOUTS or meta.get('units') != 'camera_z_meters':
        raise ValueError(f'{path}: not a {FORMAT} store')
    return meta


def register_vggt_metric(depth_m, source_hw):
    """VGGT saved-space metric map (0 invalid) -> original-pixel FP32 (NaN invalid).

    Exactly the crop inversion of ``vggt_native_depth.register_vggt_depth`` (integer nearest).
    """
    from wilddet3d.data.patch_depth_cache import vggt_rgb_spec
    geometry = vggt_rgb_spec(list(source_hw), list(depth_m.shape))
    value = np.where(depth_m > 0, depth_m, np.nan).astype(np.float32)
    left, top, right, bottom = geometry['crop_xyxy']
    yy = np.arange(bottom-top, dtype=np.int64)*value.shape[0]//(bottom-top)
    xx = np.arange(right-left, dtype=np.int64)*value.shape[1]//(right-left)
    original = np.full(tuple(source_hw), np.nan, dtype=np.float32)
    original[top:bottom, left:right] = value[yy[:, None], xx]
    return original


def read_full_depth(directory, *, video_id, preprocessing, frames, meta=None):
    """[T,1,1008,1008] FP32 metres in the centre-pad geometry (0 = invalid) and the per-frame availability.

    Frames without a stored map are all 0 and ``available`` False.
    """
    import torch
    meta = read_meta(directory) if meta is None else meta
    t = len(frames)
    out = torch.zeros(t, 1, 1008, 1008, dtype=torch.float32)
    available = [False]*t
    if meta is None:
        return out, available
    if meta['video_id'] != video_id:
        raise ValueError(f'{directory}: full depth video_id {meta["video_id"]} != {video_id}')
    spec = preprocessing
    rh, rw = spec['resized_hw']
    left, _, top, _ = spec['padding']
    if list(meta['source_hw']) != list(spec['source_hw']):
        raise ValueError(f'{directory}: full depth source_hw {meta["source_hw"]} differs from the RGB')
    kind = meta.get('kind', 'dense')
    if kind not in KINDS or (meta['layout'] == 'vggt_saved' and kind != 'dense'):
        raise ValueError(f'{directory}: invalid full depth kind {kind!r}')
    stored = set(meta['frames'])
    for step, frame in enumerate(frames):
        frame = int(frame)
        if frame not in stored:
            continue
        d = decode(read_png(Path(directory)/f'{frame}.png'))
        if meta['layout'] == 'vggt_saved':
            d = register_vggt_metric(d, spec['source_hw'])
        elif list(d.shape) != list(spec['source_hw']):
            raise ValueError(f'{directory}/{frame}.png: shape {d.shape} != source {spec["source_hw"]}')
        d = RESIZERS[kind](d, spec)
        out[step, 0, top:top+rh, left:left+rw] = torch.from_numpy(d)
        available[step] = True
    return out, available
