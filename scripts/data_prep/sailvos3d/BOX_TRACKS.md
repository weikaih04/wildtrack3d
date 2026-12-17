# SAIL-VOS 3D: 3D box tracks from per-frame meshes

SAIL-VOS 3D ships one mesh per object per frame (already in the OpenGL camera frame) but no object coordinate frame,
no 3D boxes and no poses. This note describes how `sailvos_boxes.py` turns the meshes into box tracks, why each step
is there, and what was measured. Run the check with `check_box_tracks.py`; previews with
`viz/render_previews.py --dataset sailvos3d` (arrow = box +x = facing).

## 0. Inputs and frames
- Mesh `mesh/<split>/<video>/<IIII>_<Ped|Prop|Vehicle>_…/<frame>_mesh/mesh.obj`: vertices `V` (camera frame) and
  triangles `F`. `IIII` = instance id in `visible/*.npy`.
- `camera/<frame>.yaml` `Rt` (3x4) maps the z-up GTA world to the OpenGL camera, so world vertices are
  `Rt[:, :3].T @ (V - Rt[:, 3])`. All fitting happens in this z-up world; boxes are mapped back to the camera with
  `Rt` and to OpenCV with (x, -y, -z).
- Kinds in the release: 1,981 `Ped`, 1,033 `Vehicle`, 15,773 `Prop` object tracks.

## 1. Vertex correspondence across frames (all objects)
**Problem.** GTA writes an object's sub-meshes (head, torso, legs, hair, accessories, car doors, wheels) in a
frame-dependent order. The total vertex count stays the same, but the blocks are permuted (e.g. frame 45 of
`nmt_3_rcm/0024_Ped…` starts with 4-vertex hair cards, frame 48 with a 4,159-vertex body part). Raw vertex index is
therefore not a correspondence. Registering by raw index gave torso residuals of 4.6 cm (median) / 28 cm (p90) and
torso "tilts" > 30° in 378 of 1,185 standing people.

**Fix.** Split each frame's mesh into connected components (graph of triangle edges). A component keeps its internal
vertex order, so it is identified by the signature
`(number of vertices, number of faces, md5 of its face list in local indices)`.
- Components whose signature occurs more than once in the frame (hair cards, identical wheels, bolts) are dropped.
- Signatures with ≥ 8 vertices that appear in ≥ 50 % of the object's frames are kept. Each one is subsampled to at most
  150 fixed vertex indices.
- Every frame then provides the same list of points, with a mask for components that are missing in that frame
  (`correspondences()`).

Result: torso residual 0.7 cm (median) / 4 cm (p90).

## 2. Rigid objects: vehicles and props (`rigid_track`)
1. **Reference frame.** The frame with the most matched points; ties go to the frame nearest the middle of the clip.
2. **Reference box.** A gravity-aligned box in the reference frame.
   - Yaw comes from the minimum-area rectangle of the xy convex hull (rotating calipers).
   - Local x is the long side; extents are the min/max of the vertices in that frame; z is the world up axis.
3. **Every other frame** gets a robust Kabsch fit of the matched points from the reference frame to that frame.
   - It returns a rotation R and translation t. Robust means it is refitted 3 times on the 90 % of points with the
     smallest residual, which tolerates spinning wheels and opening doors.
   - Box corners = `R · corners_ref + t`, box rotation = `R · R_ref`. Dimensions are fixed, and the rotation is fully 3D:
     vehicles tilt up to ~9° on slopes, and held props rotate freely.
4. **Fallback.** A frame with fewer than 30 matched points (LOD switch) gets a box at the min-area yaw candidate
   (k·90°) closest to the yaw of the nearest registered frame. It is flagged `registered=False`; this is the only
   step that assumes temporal continuity.
5. **Front/back is arbitrary for rigid objects.** The WildDet3D coder folds boxes to W ≤ L and yaw ∈ [0°, 180°) anyway.

Why not a per-frame min-area box? It has no notion of identity: the long axis flips 180° in 15.7 % of vehicle frames
and jumps by other angles in 2.4 %. For near-square props (books, boxes) it jumps by 90° all the time. The V2
`clip_start` rotation policy folds only a clip's first frame and marks any step > 45° as `rotation_valid=False`, so
those frames would lose rotation supervision.

## 3. People (`person_track`)
People deform, so the whole body is not registered. Only the torso is treated as rigid.

1. **Surface samples.** 6,000 area-uniform points on the mesh surface per frame (`surface_samples`).
   - Vertex density in GTA ped meshes is dominated by the hands and the face. A "pelvis slice" of vertices at 45–55 %
     height is mostly the two hands, so its major axis is the hand-to-hand line, which swings with the arms. Every
     shape measurement below therefore uses surface samples, not vertices.
2. **Standing frames.** Height (z extent) > 1.3 m.
   - The reference frame is the standing frame with the most matched points (middle one among those within 90 % of
     the best). If the person never stands, all frames are candidates.
3. **Torso points** (in the reference frame): matched points at 40–75 % of body height, within 22 cm horizontally
   of the pelvis centre.
4. **Torso registration**, frame to reference (never frame to frame): robust Kabsch on the torso points
   (70 % trimmed, 3 iterations) gives R_t. This works for any pose in which the torso is visible. Turning, sitting
   down and lying down all register to the same reference, and no temporal smoothness is assumed.
5. **Body lateral axis.**
   - The shoulder line in each standing frame is the major axis of the surface samples at 78–84 % height, within
     30 cm of their median.
   - Each line is mapped into the reference frame with R_tᵀ. The lines are averaged as axes (angle doubled, mean,
     halved), which averages out arm and shoulder motion.
   - Facing (local +x) = the horizontal normal of that axis.
   - Other estimators tested against straight-walking direction (median per-frame angle): pelvis slice 35°,
     chest 18°, torso bilateral symmetry 23°, shoulder 15°. Variants of shoulder band and radius ranged 15–20°.
6. **Per-frame box.** Facing_t = R_t applied to the reference facing, giving yaw_t. The box is gravity-aligned at
   yaw_t with extents re-fitted to that frame's vertices (limbs move, so the size changes).
7. **Front vs back.** This only sets the sign of +x and is not needed by the coder.
   - Each standing frame votes with two cues, each ~85 % per frame against walking direction:
     - toes: the feet extend further in front of the ankles than behind;
     - knees: the knees sit in front of the ankle–hip line.
   - `info['facing']` is `vote` if the vote agreement is ≥ 0.3, else `unknown`.
   - Cues tested and rejected (per-frame agreement): head vertex density (83 % on vertices but 35 % on surface
     samples, i.e. a vertex-density artefact), face extent (65 %), chest/butt protrusion (48–56 %),
     head-forward-of-pelvis (75 %).
8. **Fallback.** Frames without a torso registration (too few matched points) get the min-area yaw candidate nearest
   to the closest registered frame (`registered=False`).

## 4. Measurements (`check_box_tracks.py`, every 3rd frame)
| | people (1,820) | vehicles (942) | props (2,780 sampled) |
|---|---|---|---|
| rotation step > 45° between consecutive frames, per-frame min-area box | 30.9 % | 8.1 % | 23.7 % |
| same, tracked boxes | **1.6 %** | **0.09 %** | **0.4 %** |
| frames registered (rest = fallback) | 85.5 % | 94.3 % | 79.4 % |
| registration residual (median) | 0.7 cm torso | 0.0005 cm | 0.0001 cm |

- **People, facing line vs straight walking.** Straight walking means the pelvis moves 2–12 cm per frame and its
  direction is stable within 15° over ±6 frames. Over 352 walkers the angle is median 16°, p75 37°, p90 65°. This is
  an upper bound on the error: cutscene characters also strafe and turn while moving, and the tail did not change
  with any estimator variant.
- **Front/back** agrees with walking direction for 84 % of walkers; 27 % of people are `unknown`.
- **Moving vehicles (618).** The motion direction lies along the box long axis (|cos| median 1.00, p10 0.99), which
  confirms the world frame from `Rt`.
- **Tightness** on fbi_5_ext: the box / vertex-extent volume ratio is 1.00 for all 48 objects.

## 5. Known limitations
- About 15 % of person frames and 21 % of prop frames fall back to the nearest-yaw rule (LOD switches or too few
  unique components). 536 small props (wood, bricks, paper) never reach 30 matched points. A rigid fit needs only
  3 points, so the threshold can be lowered.
- Lying people: torso registration still works, but a gravity-aligned box at the torso yaw is a loose fit, and
  "facing" is not meaningful for them.
- Non-human peds (animals) are handled like people.
- Rigid objects carry their reference-frame box. If the reference frame had a door open, every frame's box includes
  the open door.
