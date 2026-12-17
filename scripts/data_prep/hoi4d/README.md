# HOI4D

Source: [hoi4d.github.io](https://hoi4d.github.io) (CC BY-NC 4.0), public OneDrive links (a Baidu mirror also exists).
Egocentric RGB-D (1920×1080) videos of hands manipulating objects, 16 categories.

```bash
# one process per file is much faster (OneDrive throttles each connection)
for p in rgb cad annotations camera_params hand_pose; do python download_hoi4d_onedrive.py --out <RAW> --part $p & done
for i in 0 1 2 3 4 5 6; do python download_hoi4d_onedrive.py --out <RAW> --part depth --file HOI4D_depth_video.tar.gz$i & done
wait
bash extract_hoi4d.sh <RAW> <OUT> [--delete-archives]
```
Download is 175 GB. After extraction: 2,973 sequences, each with `align_rgb/image.mp4`,
`align_depth/depth_video.avi` and `objpose/<frame>.json`. Each objpose file lists the objects in that frame as
`{id, label, center{x,y,z}, dimensions{length,width,height}, rotation{x,y,z}}` — a 3D box per frame and object
with a persistent id. Camera intrinsics come from `camera_params.zip`. Keep `HOI4D_annotations.zip` if you also
need the 2D masks / panoptic segmentation (not extracted by default).
