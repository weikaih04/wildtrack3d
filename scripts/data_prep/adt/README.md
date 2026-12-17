# Aria Digital Twin (ADT)

Source: [projectaria.com/datasets/adt](https://www.projectaria.com/datasets/adt/) (ADT license: non-commercial
research, no redistribution). Sign up, accept the license and download the CDN link files
(`ADT_download_urls.json`, optionally `AriaDigitalTwin_ATEK_download_urls.json`, `DTC_objects_ADT_download_urls.json`).
The links are personal and **expire after 14 days** — keep them in a private directory, never in the repo.

236 sequences, 2 apartments, 398 object instances (74 dynamic), RGB 1408×1408 fisheye at 30 Hz, GT depth,
instance segmentation, per-timestamp 3D boxes. Sizes of the per-sequence groups: main VRS 433 GB, depth 1.3 TB,
segmentation 94 GB, synthetic 208 GB, MPS 211 GB, main_groundtruth 10.7 GB.

## Video data for 3D box tracking (main path)

```bash
pip install projectaria-tools av
python scripts/data_prep/adt/adt_raw_to_video.py --links ~/.secrets/adt/ADT_download_urls.json \
    --gt-dir <dir with *_main_groundtruth.zip> --out <ADT_VIDEO> --tmp <scratch> --procs 16 [--stride 5]
```
Streams one sequence at a time (main VRS + depth + segmentation, ~8 GB, deleted after conversion) and reads it with
the official `AriaDigitalTwinDataProvider` (with-skeleton depth/masks when the sequence has body tracking).
- Undistortion = ATEK's `undistort_to_linear_camera` + `rotate_image_cw90deg`: linear camera with the fisheye fx
  (610.94 at 1408²), RGB bilinear, depth / masks nearest neighbour, then 90° clockwise. K and `T_device_camera` come
  from `rotate_camera_calib_cw90deg`.
- 6 FPS = every 5th frame of the 30 Hz RGB stream; depth, masks, poses and boxes are queried at the RGB timestamp
  (|dt| ≈ 0.1 ms).
- Native 3D annotations are kept as is (no category remapping): `adt_id`, `name`, `prototype_name`, `category`,
  `motion_type`, `rotational_symmetry`, object-frame AABB, `T_world_object` (once for static objects, per frame for
  dynamic ones). Per frame: `T_world_camera` and `visible {idx: [pixels, x0, y0, x1, y1]}` from the instance mask.

Output per sequence: `rgb.mp4` (H.264 CRF 18), `depth.tar` (uint16 mm), `seg.tar` (uint16 local instance index),
`annotations.json` — see the docstring. Check on the 10 s sample sequence: projected 3D boxes vs mask boxes
IoU median 0.76 over 382 objects, 98.8 % valid depth; identical bytes on re-run.

Caveats:
- **Humans:** depth and masks for people come from a generic body mesh driven by the body-tracking skeleton;
  fingers are not tracked, so hands appear open in depth while the RGB shows them gripping objects. Measured on
  seq140 (edge alignment of rendered mask vs RGB, frames −1/0/+1): static 10.3/**12.4**/10.4, dynamic objects
  6.1/**8.6**/6.1, humans 3.6/**4.4**/3.8 — all peak at 0, i.e. no time offset; humans are simply inaccurate.
  Mask depth as invalid on pixels whose instance has `instance_type == "HUMAN"`.
- No temporal offset between RGB and rendered GT (raw-stream test: best shift −2 ms in ±200 ms).
- The undistorted RGB keeps the black fisheye border (outside the valid radius, depth is 0 there).

## ATEK (alternative, not used for training)
`AriaDigitalTwin_ATEK_download_urls.json` → `cubercnn` WebDataset shards (122 GB): the same undistortion, but
5 Hz, coarse cubercnn categories (many `other`), no depth / masks. `adt_depth_for_atek.py` adds GT depth to those
frames if ATEK is used anyway.
