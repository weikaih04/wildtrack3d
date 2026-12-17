# SAIL-VOS 3D

Source: [sailvos.web.illinois.edu](https://sailvos.web.illinois.edu) — synthetic GTA-V video with per-frame object meshes,
depth, visible/amodal instance masks and cameras. Distributed on request (the authors e-mail two download scripts with
personal Box links); terms: non-commercial research only, no redistribution, you must own GTA V.

```bash
python scripts/data_prep/sailvos3d/download_sailvos3d.py --scripts download_sailvos3d.sh download_sailvos3d_depth.sh --out <RAW>
bash scripts/data_prep/sailvos3d/extract_sailvos3d.sh <RAW> <OUT> 48     # 48 parallel unzips for the 1.76 M mesh files
```
Download 530 GB (voxels skipped). Layout after extraction:
- `sailvos3d/<video>/{images/NNNNNN.bmp (1280×800), depth/NNNNNN.npy, visible/NNNNNN.npy (int16 instance id),
  camera/NNNNNN.yaml, rage_matrices/NNNNNN.npz}`
- `mesh/{train,val}/<video>/<IIII>_<Ped|Prop>_<name>…/<NNNNNN>_mesh/mesh.obj` — one mesh per object per frame;
  `IIII` (first 4 digits) = the instance id in `visible`.
- `annotation/{train,val}_24.json` (COCO-style 2D), `split/split_{train,val}.txt` (162 / 40 videos).

Conventions (verified on sol_5_mcs_1):
- **Meshes are already in the camera frame** (OpenGL: −Z forward, +Y up). OpenCV camera = (x, −y, −z).
  Projected vertex extents match the instance-mask boxes to ~2 px.
- `camera/*.yaml` `K` has the principal point at the image centre: K_cv = [[fx, 0, W/2], [0, fy, H/2], [0, 0, 1]].
- **Depth is a GTA depth buffer, not metres**: `ndc_z = d / 6 − 4e-5`; camera point = `[x_ndc, y_ndc, ndc_z, 1] @ P_inv`
  (row vectors, divide by w; `P_inv` from `rage_matrices`), camera-Z = −z. Checked: median depth on each object's mask
  lies inside that object's mesh Z range.
- `camera/*.yaml` `Rt` maps the **z-up GTA world** to the OpenGL camera (world up ≈ camera +y for a level camera;
  static objects stay fixed in world coordinates).
- No object coordinate frame is given — per-frame meshes only. Boxes come from [`sailvos_boxes.py`](sailvos_boxes.py);
  the full method, parameters, rejected alternatives and measurements are in [BOX_TRACKS.md](BOX_TRACKS.md)
  (`rigid_track` for props / vehicles, `person_track` for peds; `load_object_frames` reads a mesh dir):
  - **Vertex index is not a correspondence.** GTA dumps the sub-meshes (head, torso, legs, accessories, doors) in a
    frame-dependent order with the same total count. Correspondence is rebuilt per connected component, identified by
    (n_vertices, n_faces, hash of its local face list); components repeated within a frame are dropped.
  - **Rigid objects**: one gravity-aligned box (min-area rectangle of the xy hull × z extent) in a reference frame,
    carried to every frame by robust Kabsch on the matched vertices — fixed dimensions, full 3D rotation (vehicles tilt
    up to ~9° on slopes; held props rotate freely). Front / back is arbitrary.
  - **People**: torso (40–75 % height) registered frame-to-reference (no temporal smoothness assumed); lateral axis =
    axial mean of the shoulder line over all standing frames in the reference frame, measured on area-uniform surface
    samples (vertex density is dominated by hands and face — vertex-based pelvis slices mostly picked up the hands);
    facing = its normal, local +x. Boxes are gravity-aligned at that yaw, extents re-fitted per frame. Sitting / lying
    frames reuse the torso registration. Front / back (sign of +x) by a toe + knee vote, `info['facing']` = `vote` or
    `unknown`; irrelevant for the WildDet3D coder, which folds boxes to W ≤ L, yaw ∈ [0°, 180°).
  - Frames whose matched vertices are too few (LOD switch) fall back to the min-area yaw candidate (k·90°) nearest to
    the closest registered frame (`registered=False`).
  - Check (`check_box_tracks.py`, every 3rd frame, 1,820 peds / 942 vehicles / 2,780 sampled props): rotation steps
    > 45° between consecutive frames — what the `clip_start` rotation policy marks invalid — drop from 30.9 % / 8.1 % /
    23.7 % with per-frame min-area rectangles to 1.6 % / 0.09 % / 0.4 %. Vehicle registration residual 0.0005 cm
    (median). Person facing line vs straight-walking direction (352 walkers): median 16°, p75 37°, p90 65° — an upper
    bound on the error, as cutscene characters also strafe and turn while moving. Front / back matches walking
    direction for 84 % of walkers.
- **31 of 202 videos have no RGB in the official release** (e.g. ah_1_mcs_1): the train images zip itself lists only
  141 of the train videos (central directory read remotely); depth / masks / meshes exist for all. 171 videos usable.
