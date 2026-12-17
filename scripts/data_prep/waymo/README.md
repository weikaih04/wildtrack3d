# Waymo Open Dataset v2

Waymo's license forbids redistributing the data; download it yourself (`gcloud auth login`, then the
`download_waymo_v2_*.sh` scripts). Needed components: `camera_image`, `camera_box`, `camera_calibration`,
`lidar_box`, `camera_to_lidar_box_association` (+ `projected_lidar_box` for validation). Raw `lidar` is not needed.

## Image data for WildDet3D
See [WAYMO_CONVERSION_NOTES.md](WAYMO_CONVERSION_NOTES.md) (`convert_waymo_v2_to_omni3d.py`, FRONT camera, 2 Hz).

## Video data for 3D box tracking
```bash
python scripts/data_prep/waymo/slim_waymo_v2_camera.py --src <waymo_v2 root> --dst <slim root> --procs 48
```
Keeps the FRONT, FRONT_LEFT and FRONT_RIGHT cameras and every second frame (10 → 5 Hz, ~99 frames per
segment); everything else is copied unchanged. 798 train + 202 val segments, 362 GB → 125 GB.
Tracks: `lidar_box.key.laser_object_id` (7-DoF boxes in the vehicle frame). Per-frame vehicle pose:
`camera_image.[CameraImageComponent].pose.transform`; extrinsics/intrinsics: `camera_calibration`.
