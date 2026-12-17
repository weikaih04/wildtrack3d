"""Inspect the actual video training tensors with an independent geometry oracle.

Run with the repository on PYTHONPATH. No detector/coder/Vis4D projection helper
is imported: cuboid axes and projection are implemented explicitly in NumPy.
Depth colors always use a user-declared metric range, never per-frame scaling.
"""
from __future__ import annotations

import argparse
from fractions import Fraction
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


# These corners differ by one sign for each edge. Object-local xyz=(L,H,W).
SIGNS = np.array([[x, y, z] for x in (-1., 1.) for y in (-1., 1.) for z in (-1., 1.)])
EDGES = [(i, j) for i in range(8) for j in range(i + 1, 8)
         if np.count_nonzero(SIGNS[i] != SIGNS[j]) == 1]


def as_numpy(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def camera_corners(box):
    """Independent FP64 [center, W,L,H, qw,qx,qy,qz] -> camera corners."""
    box = np.asarray(box, dtype=np.float64)
    if box.shape != (10,) or not np.isfinite(box).all() or np.any(box[3:6] <= 0):
        raise ValueError("3D geometry requires finite decoded10D and positive WLH meters")
    q = box[6:]
    norm = np.linalg.norm(q)
    if not np.isfinite(norm) or abs(norm - 1.) > 1e-3:
        raise ValueError("3D geometry requires a unit wxyz quaternion")
    # Only tolerate recorded FP32 quaternion rounding; do not fix arbitrary q.
    w, x, y, z = q / norm
    rotation = np.array([
        [1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y)],
        [2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x)],
        [2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)],
    ])
    local_extents = box[[4, 5, 3]]  # WLH -> local XYZ = LHW.
    corners = (SIGNS * local_extents / 2) @ rotation.T + box[:3]
    if not np.isfinite(corners).all():
        raise ValueError("3D corner overflow; verify metric geometry")
    return corners


def project_cuboid(box, intrinsics, *, near=1e-4):
    """Return corners, pixels and only edges with both endpoints in front."""
    k = np.asarray(intrinsics, dtype=np.float64)
    if (k.shape != (3, 3) or not np.isfinite(k).all() or k[0, 0] <= 0 or k[1, 1] <= 0
            or not np.allclose(k[2], [0, 0, 1], atol=1e-6, rtol=0)
            or abs(k[0, 1]) > 1e-6 or abs(k[1, 0]) > 1e-6):
        raise ValueError("projection requires valid zero-skew input-pixel K")
    if not np.isfinite(near) or near <= 0:
        raise ValueError("near must be positive")
    corners = camera_corners(box)
    front = corners[:, 2] > near
    pixels = np.full((8, 2), np.nan)
    rays = corners[front, :2] / corners[front, 2:3]
    pixels[front, 0] = k[0, 0] * rays[:, 0] + k[0, 2]
    pixels[front, 1] = k[1, 1] * rays[:, 1] + k[1, 2]
    if not np.isfinite(pixels[front]).all():
        raise ValueError("projection overflow; verify camera and metric geometry")
    edges = [(i, j) for i, j in EDGES if front[i] and front[j]]
    return corners, pixels, edges


def _clip_line(a, b, width, height):
    """Liang-Barsky clipping avoids passing huge off-canvas values to PIL."""
    x, y = a
    dx, dy = b - a
    lo, hi = 0., 1.
    for p, q in ((-dx, x), (dx, width-1-x), (-dy, y), (dy, height-1-y)):
        if p == 0:
            if q < 0:
                return None
        else:
            ratio = q / p
            if p < 0:
                lo = max(lo, ratio)
            else:
                hi = min(hi, ratio)
            if lo > hi:
                return None
    return [(x+lo*dx, y+lo*dy), (x+hi*dx, y+hi*dy)]


def depth_image(depth, coverage, *, depth_min=0., depth_max=10.):
    depth, coverage = as_numpy(depth).squeeze(), as_numpy(coverage).squeeze()
    if depth.ndim != 2 or depth.shape != coverage.shape:
        raise ValueError("depth and coverage must be matching patch grids")
    if not np.isfinite(depth_min) or not np.isfinite(depth_max) or depth_max <= depth_min:
        raise ValueError("depth display range must be explicit increasing meters")
    if (not np.isfinite(depth).all() or not np.isfinite(coverage).all()
            or np.any((coverage < 0) | (coverage > 1))):
        raise ValueError("malformed depth/coverage")
    valid = coverage > 0
    if np.any(depth[valid] <= 0) or np.any(depth[~valid] != -1):
        raise ValueError("invalid depth sentinel or nonpositive valid metric depth")
    v = ((depth-depth_min)/(depth_max-depth_min)).clip(0, 1)
    stops = np.array([[30, 30, 130], [0, 190, 230], [255, 230, 50], [200, 25, 20]], dtype=np.float64)
    color = np.stack([np.interp(v, np.linspace(0, 1, len(stops)), stops[:, channel])
                      for channel in range(3)], axis=-1).astype(np.uint8)
    color[~valid] = [50, 50, 50]
    values = depth[valid]
    stats = dict(available=bool(valid.any()), valid_patches=int(valid.sum()), total_patches=int(valid.size),
                 mean_coverage=float(coverage.mean()), min_m=None, median_m=None, max_m=None,
                 fraction_above_display_max=0., fraction_below_display_min=0.)
    if values.size:
        stats.update(min_m=float(values.min()), median_m=float(np.median(values)), max_m=float(values.max()),
                     fraction_above_display_max=float((values > depth_max).mean()),
                     fraction_below_display_min=float((values < depth_min).mean()))
    return Image.fromarray(color), stats


def _jsonable(value):
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "detach") or isinstance(value, np.ndarray):
        return _jsonable(as_numpy(value).tolist())
    if isinstance(value, np.generic):
        return value.item()
    return value


def _draw_projection(canvas, box, k, color, label):
    corners, pixels, edges = project_cuboid(box, k)
    draw = ImageDraw.Draw(canvas)
    for i, j in edges:
        line = _clip_line(pixels[i], pixels[j], *canvas.size)
        if line is not None:
            draw.line(line, fill=color, width=3)
    inside = np.isfinite(pixels).all(-1) & (pixels[:, 0] >= 0) & (pixels[:, 0] < canvas.width)
    inside &= (pixels[:, 1] >= 0) & (pixels[:, 1] < canvas.height)
    if inside.any():
        draw.text(tuple(pixels[np.flatnonzero(inside)[0]]), label, fill=color,
                  font=ImageFont.load_default(size=max(12, round(canvas.width/35))),
                  stroke_width=1, stroke_fill=(20, 20, 20))
    return dict(corners_camera_m=corners.tolist(),
                projected_corners_px=[point.tolist() if np.isfinite(point).all() else None for point in pixels],
                edges_in_front=len(edges), edges_skipped_near_plane=len(EDGES)-len(edges))


def _write_mp4(path, frames, timestamps):
    """Preserve source time gaps via explicit PTS; no constant-fps speedup."""
    import av
    dt = np.diff(timestamps)
    nominal_rate = Fraction(float(1/np.median(dt)) if len(dt) else 6.).limit_denominator(10000)
    time_base = Fraction(1, 1000000)
    pts = [round(float(timestamp-timestamps[0])/float(time_base)) for timestamp in timestamps]
    if any(b <= a for a, b in zip(pts, pts[1:])):
        raise ValueError("source timestamp gaps are smaller than preview time-base resolution")
    with av.open(str(path), "w") as container:
        stream = container.add_stream("libx264", rate=nominal_rate)
        stream.width, stream.height = frames[0].size
        stream.pix_fmt = "yuv420p"
        stream.time_base = time_base
        stream.codec_context.time_base = time_base
        stream.options = {"crf": "20", "preset": "fast"}
        for picture, timestamp in zip(frames, pts):
            frame = av.VideoFrame.from_image(picture)
            frame.time_base = time_base
            frame.pts = timestamp
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


def render_clip(sample, output_dir, *, predictions=None, panel_size=384,
                depth_min=0., depth_max=10., write_video=False):
    """Write per-frame panels, montage.png, schema/provenance JSON and optional MP4.

    Optional predictions require explicit ``object_ids`` and ``frames`` so
    mismatched object ordering cannot silently draw another object's boxes.
    """
    inputs, targets, meta = sample["inputs"], sample["targets"], sample["meta"]
    if meta.get("schema_version") != "wildtrack_video_clip_v1":
        raise ValueError("unsupported video schema")
    if meta.get("depth_units") != "camera_z_meters":
        raise ValueError("depth units must explicitly be camera_z_meters")
    images = as_numpy(inputs["images"])
    if images.ndim != 4 or images.shape[1] != 3 or len(images) == 0:
        raise ValueError("RGB must be [T,3,H,W]")
    if not np.isfinite(images).all() or images.min() < -1.00001 or images.max() > 1.00001:
        raise ValueError("RGB must use SAM normalization [-1,1]")
    if panel_size < 64 or panel_size % 2:
        raise ValueError("panel_size must be even and at least 64")
    ids = list(inputs["object_ids"])
    t_count, _, h, w = images.shape
    times = as_numpy(inputs["timestamps_s"])
    indices = as_numpy(inputs["source_frame_indices"])
    if (times.shape != (t_count,) or indices.shape != (t_count,) or not np.isfinite(times).all()
            or np.any(np.diff(times) <= 0) or np.any(np.diff(indices) <= 0)):
        raise ValueError("source frame indices/timestamps must increase")
    if predictions is not None:
        if list(predictions["object_ids"]) != ids or len(predictions["frames"]) != t_count:
            raise ValueError("prediction object identity/time mapping differs from sample")
    k = as_numpy(inputs["intrinsics"])
    camera_valid = as_numpy(inputs["camera_valid"])
    components = as_numpy(targets["valid3d_components"])
    if k.shape != (t_count, 3, 3) or components.shape != (t_count, len(ids), 4):
        raise ValueError("camera/3D component shape differs from video schema")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    panels, records = [], []
    for t in range(t_count):
        rgb = Image.fromarray(np.rint((images[t].transpose(1, 2, 0)+1)*127.5).clip(0, 255).astype(np.uint8))
        rgb2d, rgb3d = rgb.copy(), rgb.copy()
        draw2d = ImageDraw.Draw(rgb2d)
        object_records = []
        for j, object_id in enumerate(ids):
            valid = components[t, j].astype(bool)
            box3d = as_numpy(targets["boxes3d_cam"])[t, j]
            if box3d.shape != (10,):
                raise ValueError("3D target must be decoded10D")
            if valid.any() and not camera_valid[t]:
                raise ValueError("3D components marked valid without camera")
            if valid[0] and (not np.isfinite(box3d[:3]).all() or box3d[2] <= 0):
                raise ValueError("malformed valid 3D center")
            if valid[1] and (not np.isfinite(box3d[2]) or box3d[2] <= 0):
                raise ValueError("malformed valid 3D depth")
            if valid[2] and (not np.isfinite(box3d[3:6]).all() or np.any(box3d[3:6] <= 0)):
                raise ValueError("malformed valid 3D size")
            if valid[3] and (not np.isfinite(box3d[6:]).all() or abs(np.linalg.norm(box3d[6:])-1) > 1e-3):
                raise ValueError("malformed valid 3D orientation")
            visible = bool(as_numpy(targets["visible"])[t, j])
            known = bool(as_numpy(targets["visibility_known"])[t, j])
            valid2d = bool(as_numpy(targets["box2d_valid"])[t, j])
            box2d = as_numpy(targets["boxes2d_xyxy_px"])[t, j]
            if valid2d:
                if not known or not visible or not np.isfinite(box2d).all() or np.any(box2d[2:] <= box2d[:2]):
                    raise ValueError("malformed visible 2D target")
                draw2d.rectangle(tuple(box2d), outline=(60, 255, 90), width=3)
                draw2d.text(tuple(box2d[:2]), f"manual ID={object_id}", fill=(60, 255, 90),
                            font=ImageFont.load_default(size=max(12, round(w/35))),
                            stroke_width=1, stroke_fill=(20, 20, 20))
            measured = bool(as_numpy(targets["has_measurement"])[t, j])
            segment = int(as_numpy(targets["segment_id"])[t, j])
            obj = dict(object_id=int(object_id), visibility_known=known, visible=visible,
                       box2d_valid=valid2d, box2d_xyxy_px=box2d.tolist() if valid2d else None,
                       valid3d_components=dict(zip(("center", "depth", "size", "rotation"), valid.tolist())),
                       has_measurement=measured, interpolated=(not measured) if segment >= 0 else None,
                       segment_id=segment, drawn_3d=False)
            if valid.all():
                if not camera_valid[t]:
                    raise ValueError("3D target marked valid without camera")
                obj["box3d_camera_wlh_wxyz"] = box3d.tolist()
                obj["projection"] = _draw_projection(rgb3d, box3d, k[t], (255, 220, 40), f"pseudo ID={object_id}")
                obj["drawn_3d"] = True
            if predictions is not None:
                frame_pred = predictions["frames"][t]
                pred2d = as_numpy(frame_pred["boxes2d"])
                if pred2d.shape != (len(ids), 4) or not np.isfinite(pred2d).all() or np.any(pred2d[:, 2:] < pred2d[:, :2]):
                    raise ValueError("malformed predicted 2D boxes")
                b = pred2d[j] * np.array([w, h, w, h])
                for a, c in ((b[:2], [b[2], b[1]]), ([b[2], b[1]], b[2:]),
                             (b[2:], [b[0], b[3]]), ([b[0], b[3]], b[:2])):
                    line = _clip_line(np.asarray(a), np.asarray(c), w, h)
                    if line is not None:
                        draw2d.line(line, fill=(245, 90, 255), width=2)
                obj["predicted_box2d_xyxy_px"] = b.tolist()
                if bool(frame_pred.get("head_executed", False)):
                    if not camera_valid[t]:
                        raise ValueError("predicted 3D head executed without camera")
                    p3d = as_numpy(frame_pred["boxes3d"])
                    if p3d.shape != (len(ids), 10):
                        raise ValueError("predicted 3D must use decoded camera WLH/wxyz")
                    obj["predicted_projection"] = _draw_projection(rgb3d, p3d[j], k[t], (245, 90, 255), f"pred ID={object_id}")
                    obj["predicted_box3d_camera_wlh_wxyz"] = p3d[j].tolist()
            object_records.append(obj)
        depth, stats = depth_image(inputs["depth_patches"][t], inputs["depth_coverage"][t], depth_min=depth_min, depth_max=depth_max)
        row = Image.new("RGB", (3*panel_size, panel_size+64), (20, 22, 28))
        for col, (picture, title) in enumerate(((rgb2d, "RGB + manual visible 2D (green)"),
                                              (rgb3d, "RGB + pseudo 3D (yellow); pred magenta"),
                                              (depth, f"Camera-Z depth: {depth_min:g} to {depth_max:g} m"))):
            resized = picture.resize((panel_size, panel_size), Image.Resampling.NEAREST if col == 2 else Image.Resampling.BILINEAR)
            row.paste(resized, (col*panel_size, 32))
            ImageDraw.Draw(row).text((col*panel_size+6, 6), title, fill="white")
        title = f"{meta['video_id']} | source={int(indices[t])} | time={float(times[t]):.6f}s | K={'valid' if camera_valid[t] else 'missing'} | depth={'present' if stats['available'] else 'missing'}"
        ImageDraw.Draw(row).text((6, panel_size+40), title, fill="white")
        row.save(output_dir / f"frame_{t:04d}.png")
        panels.append(row)
        def metadata_frame(name):
            value = meta.get(name)
            return _jsonable(value[t]) if isinstance(value, (list, tuple)) else None
        records.append(dict(clip_step=t, source_frame_index=int(indices[t]), timestamp_s=float(times[t]),
                            camera_valid=bool(camera_valid[t]), intrinsics_input_pixels=k[t].tolist() if camera_valid[t] else None,
                            camera_source=metadata_frame("camera_source"),
                            depth_available_before_dropout=metadata_frame("depth_available"),
                            depth_dropped=metadata_frame("depth_dropped"),
                            depth=stats, objects=object_records))
    montage = Image.new("RGB", (panels[0].width, panels[0].height*len(panels)))
    for i, picture in enumerate(panels):
        montage.paste(picture, (0, i*picture.height))
    montage.save(output_dir / "montage.png")
    report = dict(visualization_version="video_training_oracle_v1", video_id=meta["video_id"],
                  schema_version=meta["schema_version"], box_format="center_xyz,W,L,H,qw,qx,qy,qz",
                  coordinate_system="opencv_camera_x_right_y_down_z_forward", geometry_units="meters",
                  depth_color_range_m=[depth_min, depth_max], missing_depth_color_rgb=[50, 50, 50],
                  label_warning="3D targets are pseudo labels, not independent ground truth",
                  projection_implementation="independent_numpy_float64_wlh_local_lhw_v1",
                  source_metadata=_jsonable(meta), preprocessing=_jsonable(inputs.get("preprocessing")),
                  object_ids=ids, frames=records, predictions_present=predictions is not None,
                  video_time_policy="source_timestamp_differences_with_microsecond_pts" if write_video else None)
    (output_dir / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    if write_video:
        _write_mp4(output_dir / "clip.mp4", panels, times)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--rgb-root", required=True)
    parser.add_argument("--cache-root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--clip-length", type=int, default=8)
    parser.add_argument("--max-objects", type=int, default=16)
    parser.add_argument("--panel-size", type=int, default=384)
    parser.add_argument("--depth-min", type=float, default=0.)
    parser.add_argument("--depth-max", type=float, default=10.)
    parser.add_argument("--mp4", action="store_true")
    parser.add_argument("--predictions-json")
    args = parser.parse_args()
    from wilddet3d.data.legacy.sav_video import SavVideoDataset
    dataset = SavVideoDataset(args.manifest, args.rgb_root, args.cache_root, clip_length=args.clip_length,
                              max_objects=args.max_objects, random_start=False, depth_dropout=False)
    predictions = json.loads(Path(args.predictions_json).read_text()) if args.predictions_json else None
    report = render_clip(dataset[args.index], args.output, predictions=predictions,
                         panel_size=args.panel_size, depth_min=args.depth_min, depth_max=args.depth_max,
                         write_video=args.mp4)
    print(json.dumps(dict(output=str(Path(args.output).resolve()), video_id=report["video_id"],
                         frames=len(report["frames"]), objects=len(report["object_ids"]))))


if __name__ == "__main__":
    main()
