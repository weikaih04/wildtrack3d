"""Visual checks of WT3D-Video files: projected 3D boxes, 2D boxes, depth and bird's-eye view.

Everything is drawn from the converted file alone (frames, K, boxes, depth cache), so a correct
overlay proves the conversion end to end. Ground truth uses each track's colour; predictions are
drawn white with a thinner line. The heading face (local +x, the +L end; corners 1, 2, 5, 6) is
drawn thicker.
"""
from __future__ import annotations

import colorsys

import cv2
import numpy as np

from wilddet3d.data.native_preprocessing import centerpad_preprocessing

from wilddet3d.wt3d import boxes as box_ops
from wilddet3d.wt3d.depth import read_depth_cache
from wilddet3d.wt3d.frames import load_frames
from wilddet3d.wt3d.schema import ABSENT, PRESENT, SOURCE, resolve

SOURCE_NAME = {code: name for name, code in SOURCE.items()}

FRONT_FACE = {(1, 2), (5, 6), (1, 5), (2, 6)}


def track_color(track_id):
    hue = (0.61803398875*int(track_id)) % 1.0
    r, g, b = colorsys.hsv_to_rgb(hue, 0.85, 1.0)
    return int(255*r), int(255*g), int(255*b)


def _clip_segment(pa, pb, near):
    za, zb = pa[2]-near, pb[2]-near
    if za < 0 and zb < 0:
        return None
    if za < 0:
        pa = pa + (pb-pa)*(za/(za-zb))
    elif zb < 0:
        pb = pb + (pa-pb)*(zb/(zb-za))
    return pa, pb


def draw_box3d(image, center, dimensions, R, K, color, thickness=2, near=box_ops.NEAR_PLANE):
    """Draw the 12 edges of one box (clipped at the near plane) onto an RGB uint8 image."""
    corners = box_ops.corners(center, dimensions, R)
    for a, b in box_ops.EDGES:
        segment = _clip_segment(corners[a], corners[b], near)
        if segment is None:
            continue
        uv = box_ops.project(K, np.stack(segment))
        if not np.isfinite(uv).all() or np.abs(uv).max() > 1e6:
            continue
        width = thickness+1 if (a, b) in FRONT_FACE else thickness
        p, q = (tuple(int(round(v)) for v in point) for point in uv)
        cv2.line(image, p, q, color, width, cv2.LINE_AA)
    return image


def draw_box2d(image, box, color, thickness=1):
    if not box_ops.box_present(box):
        return image
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    cv2.rectangle(image, (x1, y1), (x2-1, y2-1), color, thickness, cv2.LINE_AA)
    return image


def put_text(image, text, origin, color=(255, 255, 255), scale=None):
    """Text on a dark box (robust across OpenCV versions; no outline strokes)."""
    scale = scale or max(0.4, image.shape[1]/1600)
    (w, h), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    x, y = int(origin[0]), int(origin[1])
    x = min(max(0, x), max(0, image.shape[1] - w - 4))
    y = min(max(h + 2, y), image.shape[0] - base - 1)
    cv2.rectangle(image, (x - 2, y - h - 2), (x + w + 2, y + base), (0, 0, 0), -1)
    cv2.putText(image, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)
    return image


DRAW_DOWN = False   # default of render_frame(draw_down=None): set by render_visual_tests.py --draw-down


def _project(K, P):
    P = np.asarray(P, np.float64)
    if P[2] <= 1e-3:
        return None
    uv = np.asarray(K, np.float64) @ P
    return int(round(uv[0]/uv[2])), int(round(uv[1]/uv[2]))


def _arrow(image, a, b, color, thickness):
    cv2.arrowedLine(image, a, b, (0, 0, 0), thickness+2, cv2.LINE_AA, tipLength=0.25)
    cv2.arrowedLine(image, a, b, color, thickness, cv2.LINE_AA, tipLength=0.25)


def draw_down_axes(video, row, image, K, thickness):
    """Box local y (WildDet3D 'down') of every valid box as an arrow from its centre, and the video's
    gravity (camera.gravity_world + world_from_camera) as a 'g' arrow in the top-right corner."""
    a = video.arrays
    for column in range(video.num_tracks):
        if not a['valid3D'][row, column]:
            continue
        c, d, R = a['center_cam'][row, column], a['dimensions'][row, column], a['R_cam'][row, column]
        p0 = _project(K, c)
        p1 = _project(K, c + np.asarray(R)[:, 1]*(float(d[1])/2 + 0.3*float(max(d))))
        if p0 and p1:
            _arrow(image, p0, p1, (255, 255, 0), thickness)
    g = video.meta.get('camera', {}).get('gravity_world')
    pose = a.get('world_from_camera')
    if g is not None and pose is not None:
        down_c = np.asarray(pose[row], np.float64)[:3, :3].T @ (-np.asarray(g, np.float64))
        d2 = down_c[:2] / max(np.linalg.norm(down_c[:2]), 1e-6)
        h, w = image.shape[:2]
        L = max(30, int(0.06*min(h, w)))
        o = (w - 2*L, 2*L)
        _arrow(image, o, (int(o[0] + d2[0]*L), int(o[1] + d2[1]*L)), (255, 64, 255), thickness+1)
        put_text(image, 'g', (o[0] + 6, o[1] - L//2), (255, 64, 255))


def render_frame(video, row, image, *, columns=None, predictions=None, draw_proj=False, draw_down=None):
    """Overlay GT (and optional predictions {track_id: dict(center_cam, dimensions, R_cam)}).
    ``draw_down``: also draw every box's local y (down) axis and the video's gravity (default DRAW_DOWN)."""
    a = video.arrays
    out = np.ascontiguousarray(image.copy())
    K = video.K(row)
    columns = range(video.num_tracks) if columns is None else columns
    thickness = max(1, int(round(out.shape[1]/800)))
    for column in columns:
        track = video.meta['tracks'][column]
        tid, color = track['track_id'], track_color(track['track_id'])
        presence = int(a['presence'][row, column])
        if presence == PRESENT:
            draw_box2d(out, a['bbox2D_tight'][row, column], color, 1)
            if draw_proj:
                draw_box2d(out, a['bbox2D_proj'][row, column], color, 1)
        if a['valid3D'][row, column] and presence != ABSENT:
            draw_box3d(out, a['center_cam'][row, column], a['dimensions'][row, column], a['R_cam'][row, column],
                       K, color, thickness+1 if presence == PRESENT else 1)
        label_box = a['bbox2D_tight'][row, column]
        if not box_ops.box_present(label_box):
            label_box = a['bbox2D_trunc'][row, column]
        if box_ops.box_present(label_box) and presence == PRESENT:
            name = track.get('category_name') or ''
            tag = SOURCE_NAME.get(int(a['box3d_source'][row, column]), '?')[0]
            put_text(out, f'{tid} {name} [{tag}]', (label_box[0]+2, max(12, label_box[1]-4)), color)
        if predictions and tid in predictions:
            p = predictions[tid]
            if p.get('center_cam') is not None:
                draw_box3d(out, p['center_cam'], p['dimensions'], p['R_cam'], K, (255, 255, 255), thickness)
    if DRAW_DOWN if draw_down is None else draw_down:
        draw_down_axes(video, row, out, K, thickness)
    meta = video.meta
    stamp = f'{meta["dataset"]}/{meta["video_id"]}  frame {int(a["frame_index"][row])}  t={a["timestamp_s"][row]:.2f}s'
    put_text(out, stamp, (8, 22))
    return out


def depth_overlay(video, row, image, *, root=None, alpha=0.55, max_depth=None):
    """Blend the 72x72 depth patches of this frame (mapped back to original pixels) onto the image."""
    depth_info = video.meta['modalities'].get('depth')
    if not depth_info:
        return None
    _, indices, patches, coverage = read_depth_cache(resolve(depth_info['path'], root))
    slots = np.flatnonzero(indices == int(video.arrays['frame_index'][row]))
    if not len(slots):
        return None
    height, width = video.image_hw
    spec = centerpad_preprocessing([height, width])
    block = spec['patch_size']
    depth = np.kron(patches[slots[0]], np.ones((block, block), np.float32))
    cov = np.kron(coverage[slots[0]], np.ones((block, block), np.float32))
    left, _, top, _ = spec['padding']
    rh, rw = spec['resized_hw']
    depth, cov = depth[top:top+rh, left:left+rw], cov[top:top+rh, left:left+rw]
    depth = cv2.resize(depth, (width, height), interpolation=cv2.INTER_NEAREST)
    cov = cv2.resize(cov, (width, height), interpolation=cv2.INTER_NEAREST)
    valid = cov > 0
    out = image.copy()
    if valid.any():
        top_depth = max_depth or float(np.percentile(depth[valid], 98))
        scaled = np.clip(depth/max(top_depth, 1e-6), 0, 1)
        colored = cv2.applyColorMap((255*(1-scaled)).astype(np.uint8), cv2.COLORMAP_TURBO)[..., ::-1]
        out[valid] = ((1-alpha)*out[valid] + alpha*colored[valid]).astype(np.uint8)
        put_text(out, f'depth 0-{top_depth:.1f} m, coverage {valid.mean():.0%}', (8, 22))
    return out


def bev_image(video, rows, *, size=480, predictions=None, extent=None):
    """Top-down camera-frame view (x right, z forward) of GT footprints over the given rows."""
    a = video.arrays
    canvas = np.full((size, size, 3), 24, np.uint8)
    valid = a['valid3D'][rows] & (a['presence'][rows] != ABSENT)
    if extent is None:
        zs = a['center_cam'][rows][..., 2][valid]
        xs = a['center_cam'][rows][..., 0][valid]
        far = float(np.percentile(zs, 95)) if len(zs) else 10.
        side = float(np.percentile(np.abs(xs), 95)) if len(xs) else 5.
        extent = max(far*1.15, side*2.3, 1.0)

    def to_px(x, z):
        return (int(size/2 + x/extent*size), int(size - z/extent*size))

    cv2.line(canvas, to_px(0, 0), to_px(-extent, extent), (90, 90, 90), 1)
    cv2.line(canvas, to_px(0, 0), to_px(extent, extent), (90, 90, 90), 1)
    for i, row in enumerate(rows):
        recent = i == len(rows)-1
        for column in range(video.num_tracks):
            if not valid[i, column]:
                continue
            c = box_ops.corners(a['center_cam'][row, column], a['dimensions'][row, column], a['R_cam'][row, column])
            hull = cv2.convexHull(np.array([to_px(x, z) for x, _, z in c], np.int32))
            color = track_color(video.meta['tracks'][column]['track_id'])
            if recent:
                cv2.polylines(canvas, [hull], True, color, 2, cv2.LINE_AA)
            else:
                cx, _, cz = a['center_cam'][row, column]
                cv2.circle(canvas, to_px(cx, cz), 1, color, -1)
    put_text(canvas, f'BEV {extent:.1f} m', (6, 18), scale=0.45)
    return canvas


def _fit(image, height):
    scale = height/image.shape[0]
    return cv2.resize(image, (max(1, int(round(image.shape[1]*scale))), height), interpolation=cv2.INTER_AREA)


def predictions_at(aligned, video, row, threshold=0.5):
    """{track_id: box} of an ``Aligned`` prediction at one frame row (visible, with a 3D box)."""
    if aligned is None:
        return None
    return {tid: dict(center_cam=aligned.center_cam[row, j], dimensions=aligned.dimensions[row, j], R_cam=aligned.R_cam[row, j])
            for j, tid in enumerate(video.track_ids) if aligned.has_box3d[row, j] and aligned.score[row, j] >= threshold}


def contact_sheet(video, rows, *, root=None, tile_height=360, with_depth=True, with_bev=True, aligned=None):
    """One row per frame: [GT (+ prediction in white) | depth overlay | BEV trajectory up to that frame]."""
    images = load_frames(video, rows, root=root)
    lines = []
    for k, (row, image) in enumerate(zip(rows, images)):
        tiles = [_fit(render_frame(video, row, image, predictions=predictions_at(aligned, video, row)), tile_height)]
        if with_depth and video.meta['modalities'].get('depth'):
            overlay = depth_overlay(video, row, image, root=root)
            if overlay is None:  # keep columns aligned: frame without a depth observation
                overlay = (image*0.35).astype(np.uint8)
                put_text(overlay, 'no depth for this frame', (8, 22))
            tiles.append(_fit(overlay, tile_height))
        if with_bev:
            history = [r for r in range(0, row+1)]
            tiles.append(_fit(bev_image(video, history[-60:]), tile_height))
        lines.append(np.concatenate(tiles, 1))
    width = max(line.shape[1] for line in lines)
    lines = [np.pad(line, ((0, 0), (0, width-line.shape[1]), (0, 0))) for line in lines]
    return np.concatenate(lines, 0)


def write_gif(video, path, rows, *, root=None, tile_height=360, fps=4):
    import imageio.v2 as imageio

    frames = []
    images = load_frames(video, rows, root=root)
    for row, image in zip(rows, images):
        tile = _fit(render_frame(video, row, image), tile_height)
        bev = _fit(bev_image(video, list(range(0, row+1))[-60:]), tile_height)
        frames.append(np.concatenate([tile, bev], 1))
    imageio.mimsave(path, frames, duration=1000/fps, loop=0)   # imageio>=2.28 pillow plugin: milliseconds
    return path
