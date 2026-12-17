# CA-1M

Source: [apple/ml-cubifyanything](https://github.com/apple/ml-cubifyanything) (CC BY-NC-ND). One WebDataset tar
per capture: 3,117 train + 106 val (as of 2026-10), 1.83 TB, 2,122,772 frames at 10 FPS, 1024×768 RGB PNG.

```bash
bash scripts/data_prep/ca1m/download_ca1m.sh <CA1M_ROOT> 24        # ~1.4 GB/s from Apple's CDN
python scripts/data_prep/ca1m/index_ca1m_tars.py <CA1M_ROOT> 32     # every tar readable, writes index.jsonl
```

## Image data for WildDet3D
See [CA1M_CONVERSION_NOTES.md](CA1M_CONVERSION_NOTES.md) (`convert_ca1m_to_omni3d.py`, every 10th frame).

## Video data for 3D box tracking
```bash
python scripts/data_prep/ca1m/ca1m_to_video.py --src <CA1M_ROOT> --out <CA1M_VIDEO_ROOT> \
    [--shard 0 --num-shards 2] --procs 64      # needs PyAV with libx264
```
Per capture `<out>/<split>/<video_id>/`:
- `rgb.mp4` — every frame, H.264 CRF 18 yuv420p, constant 10 fps, GOP 20. Decoded frame `i` ↔ `annotations.frames[i]`
  (checked at conversion). Reads with `wilddet3d.data.clip_ops.decode_video_frames`.
- `gt_depth.tar` — `<i:06d>.png`, FARO-rendered GT depth, uint16 mm, 512×384 (0 = unregistered).
- `annotations.json` — per frame: `timestamp`, `K_rgb`, `K_depth`, `RT`, `T_gravity`, `instances`
  (`{id (UUID, stable across frames), category, position, scale, R, corners}`); plus `world_instances`.

Each instance's `corners` follow CA-1M's own vertex order (not x/y/z-bit order); rebuild them from
`position`, `scale` (full extents) and `R` if your code assumes another order.

The ARKit LiDAR depth (256×192) and confidence maps are dropped. Size ≈ 16% of the source tars
(~300 GB for everything). Objects in CA-1M are static; tracks come from camera motion.

Format choice (one 1,166-frame capture): H.264 CRF 18 = 11% of PNG, PSNR 41 dB, 2.5 ms/frame decode;
JPEG q95 22% / 45 dB / 5.3 ms; WebP q90 9.5% / 42.7 dB / 11 ms. mp4 matches the SA-V decode path.
Before writing a converter to model inputs, confirm the coordinate frame of `instances` with the official
reader: transforming `world_instances` corners by `inv(RT)` (GT camera) differs by ~1 m from the per-frame
corners, so the per-frame boxes are likely in the RGB ("wide") camera frame rather than the GT-depth camera
frame (not yet verified).
