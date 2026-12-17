# EmbodiedScan

Annotations: [OpenRobotLab/EmbodiedScan](https://github.com/OpenRobotLab/EmbodiedScan) — official route is the request
form in its `data/README.md`. An unofficial HF mirror (`cjfcsjt/embodiedscan`, `embodiedscan.zip`, 300 MB zipped /
18.6 GB unzipped) contains the v1 release (2024-04): `embodiedscan_infos_{train,val,test}.pkl`, visual-grounding
JSONs and occupancy.

`embodiedscan_infos_train.pkl` (mmengine-style dict `{metainfo, data_list}`): 3,113 scans — ScanNet 958,
3RScan 943, Matterport3D 1,212; 288 categories in `metainfo.categories`. Per scan: `images[]` with `img_path`,
`depth_path`, `cam2global` (4×4), `visible_instance_ids`; `cam2img`, `depth_cam2img`, `axis_align_matrix`;
`instances[]` with `bbox_3d` (9-DoF: center xyz, size xyz, euler zxy), `bbox_label_3d`, `bbox_id`.
Boxes are static in the (axis-aligned) world frame; per-frame tracks = project with `cam2global`, visibility from
`visible_instance_ids` / depth.

Images: only every 10th frame of each scan is annotated (`posed_images/<scene>/00000.jpg, 00010.jpg, …`, ≈3 FPS).
- ScanNet: `../scannet/download_scannet_posed_frames.sh` (official .sens + EmbodiedScan's converter, or the HF mirror).
- 3RScan: official request form (`<scan>/sequence/frame-XXXXXX.color.jpg / .depth.pgm / .pose.txt`). The 3D-MOOD copy
  of 3RScan only has 10 val scans as jpg without poses/depth — not usable.
- Matterport3D: not used for tracking — its images are panoramic sweeps at discrete viewpoints, not continuous
  video. (An unofficial mirror, HF `huh2332/mp3d_backup`, has the original colour images but no depth.)
