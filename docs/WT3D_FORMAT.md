# WT3D-Video v1 data format

One format for training and benchmark videos. Code: `wilddet3d/wt3d/schema.py` (reader, writer, validator).
Every converter writes this format and every training and evaluation reader uses the same functions.

## 1. 3D box convention (same as WildDet3D / Omni3D)

| Field | Shape | Meaning |
|---|---|---|
| `center_cam` | [3] | box centre in the OpenCV camera frame (x right, y down, z forward), metres |
| `dimensions` | [3] | **[W, H, L]**, metres |
| `R_cam` | [3,3] | rotation from the box frame to the camera frame, det = +1 |

The field order of `dimensions` is [W, H, L], but the box-frame axes are x = L (heading), y = H, z = W. The eight
corners are `center_cam + R_cam @ (s_i * [L, H, W] / 2)` with signs
`s = (-,-,-) (+,-,-) (+,+,-) (-,+,-) (-,-,+) (+,-,+) (+,+,+) (-,+,+)`. Corners are not stored; they are
computed from the three fields.

2D boxes are `xyxy` in pixels of the original image, -1 when missing, with three sources:
`bbox2D_tight` (tight box of the visible part), `bbox2D_proj` (projection of the 3D box) and `bbox2D_trunc`
(projection clipped to the image). Pixel coordinates are continuous: pixel centres are at 0.5.

## 2. Files

```
<WT3D_ROOT>/wt3d_v1/<dataset>/<split>/
  index.jsonl              one line per video
  videos/<video_id>.npz    one file per video: meta_json + arrays (+ optional masks)
```

Source videos, frame images and depth are not copied; a file stores their paths relative to `WT3D_ROOT` and
their checksums.

### 2.1 `index.jsonl`

```json
{"video_id": "sav_000123", "dataset": "sav", "split": "test", "path": "videos/sav_000123.npz",
 "sha256": "...", "bytes": 81234, "num_frames": 121, "num_tracks": 4, "gt_quality": "pseudo"}
```

### 2.2 `meta_json`

A JSON string stored in the `.npz`:

| Key | Content |
|---|---|
| `schema`, `schema_version` | `"wt3d_video"`, `1` |
| `video_id`, `dataset`, `split`, `license` | identifiers |
| `gt_quality` | `human`, `pseudo` or `synthetic` |
| `source` | `kind` (`video` or `frames`), `path`, `sha256`, `native_fps`, `width`, `height`, `time_base` (`native_fps`: `timestamp_s = frame_index / native_fps` exactly; `sensor`: device timestamps; `nominal`: assumed rate) |
| `camera` | `model`, `undistorted`, `intrinsics` (`static` or `per_frame`), `pose` (`world_from_camera` or `none`), `gravity_world` (optional) |
| `modalities` | optional extra inputs, e.g. `depth` with its format, path and checksum |
| `tracks` | one entry per object, in array order: `track_id`, `category_name` (free text or null), `prompt` (`frame_index`, `source`, `bbox2D`), `rigid`, `symmetry`, `source_ids` |
| `provenance` | converter, code revision and input checksums |

### 2.3 Arrays

F = stored frames, N = tracks (same order as `tracks`).

Per frame:

| Name | Shape / dtype | Meaning |
|---|---|---|
| `frame_index` | [F] int64 | frame number in the source video, strictly increasing; the only key used to join modalities |
| `timestamp_s` | [F] float64 | seconds; every temporal metric uses it |
| `K` | [3,3] or [F,3,3] float32 | intrinsics in original-image pixels |
| `world_from_camera` | [F,4,4] float32, optional | camera pose |
| `camera_valid` | [F] bool, optional | the camera of the frame is known (3D boxes need it) |
| `frame_path` | [F] str, required when `source.kind = frames` | frame image path; `<archive>.tar::<member>` reads a frame inside a tar or zip |

Per object and frame:

| Name | Shape / dtype | Meaning |
|---|---|---|
| `presence` | [F,N] int8 | 1 present, 0 absent, -1 unknown |
| `center_cam`, `dimensions`, `R_cam` | [F,N,3], [F,N,3], [F,N,3,3] float32 | section 1 |
| `valid3D` | [F,N] bool | the 3D box of this frame is usable |
| `valid3D_components` | [F,N,4] bool | centre, depth (z), dimensions, rotation usable separately |
| `rotation_valid` | [F,N] bool | the rotation is usable (default: the rotation component above) |
| `box3d_source` | [F,N] uint8 | 0 none, 1 measured, 2 interpolated, 3 smoothed, 4 manual |
| `bbox2D_tight`, `bbox2D_proj`, `bbox2D_trunc` | [F,N,4] float32 | section 1, -1 when missing |
| `visibility`, `truncation` | [F,N] float32 | fraction in 0..1, -1 unknown |
| `behind_camera`, `ignore` | [F,N] bool | behind the camera; ignored by the evaluation |
| `lidar_pts` | [F,N] int32 | LiDAR points in the box, -1 unknown |
| `depth_error` | [F,N] float32 | -1 unknown |
| `segment_id` | [F,N] int32 | segment label of the frame's 3D box, -1 none |

Optional masks: `mask_rle` [M] uint8 (all COCO RLE count strings concatenated) and `mask_index` [M',4] int64
(frame row, track column, offset, length), at the original resolution.

### 2.4 Rules

1. 3D quantities are in the OpenCV camera frame, in metres; world-frame information appears only in
   `world_from_camera` and `gravity_world`.
2. A missing box is expressed by the `valid*` flags, with its values set to 0.
3. Frames with `presence = -1` are not scored for presence. A frame without annotation is never a negative.
4. Every cross-modal alignment uses `frame_index`, never the array row.
5. The prompt of a track is not read from `tracks[].prompt` at evaluation time; the benchmark's prompt rule is
   applied to the stored arrays (`schema.prompted_view`, `docs/WT3D_BENCHMARK.md`).

### 2.5 Validation

`schema.write_video` refuses a file that fails `schema.validate`: field set, shapes and dtypes; orthonormal
`R_cam` with det = +1; positive dimensions; valid `K`; strictly increasing `frame_index`; `timestamp_s`
consistent with `time_base`; a 2D box source wherever an object is present.
