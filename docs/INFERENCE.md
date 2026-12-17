# Inference

## Setup

```bash
export PYTHONPATH=$(pwd):$PYTHONPATH
source configs/final/wildtrack3d.env.sh     # the model switches of the paper (docs/MODEL.md)
```

The config file sets how the model is built; the checkpoint then provides the weights. Inference needs one GPU.

## Track objects in a video

```python
import numpy as np
from wilddet3d.tracker import WildTrack3D, default_intrinsics, read_video

model = WildTrack3D.from_checkpoint("ckpt/model.ckpt")

frames = read_video("video.mp4", fps=2)
K = default_intrinsics(*frames[0].shape[:2], hfov_deg=60)
boxes = np.array([[410, 220, 630, 540], [80, 300, 190, 420]])     # two objects, xyxy on frames[0]

results = model.track(frames, boxes, K)
```

| Argument | Meaning |
|---|---|
| `frames` | list of RGB `uint8` arrays `[H, W, 3]`, in time order |
| `boxes` | `[N, 4]` 2D boxes `x1, y1, x2, y2` in pixels of `frames[0]`, one per object |
| `K` | `3x3` camera intrinsics in pixels of the original frames; `default_intrinsics(H, W, hfov_deg)` builds one from a horizontal field of view when the camera is unknown |

`results[t]` describes frame `t`:

| Key | Shape | Meaning |
|---|---|---|
| `score` | `[N]` | presence of each object (1 on the prompt frame) |
| `masks` | `[N, H, W]` bool | masks at the video resolution |
| `center` | `[N, 3]` | box centres in metres, OpenCV camera frame (x right, y down, z forward) |
| `dims` | `[N, 3]` | `[W, H, L]` in metres |
| `R` | `[N, 3, 3]` | rotation from the box frame to the camera frame |
| `depth` | `[h, w]` | the model's metric depth map of the frame |

Box corners follow the WildDet3D / Omni3D convention: the box-frame axes are x = L, y = H, z = W, and the eight
corners are `center + R @ (s * [L, H, W] / 2)` (`docs/WT3D_FORMAT.md`, section 1).
`wilddet3d.eval.track3d.visualize.draw_box3d` draws a box on a frame.

## Detect / ground objects in an image (3D detection tutorial)

The same checkpoint detects objects in 3D from a single image, using the prompt interface of WildDet3D.

### 1. Load model and image

```python
import numpy as np
from PIL import Image
from wilddet3d.tracker import WildTrack3D, default_intrinsics

model = WildTrack3D.from_checkpoint("ckpt/model.ckpt")
image = np.array(Image.open("image.jpg").convert("RGB"))            # [H, W, 3] uint8
K = default_intrinsics(*image.shape[:2], hfov_deg=60)               # optional 3x3 intrinsics in pixels
```

If `K` is omitted, `detect` sets the focal length to `max(H, W)` with the principal point at the image centre.

### 2. Choose a prompt mode

Pass **one** prompt type (`texts`, `boxes`, or `points`) to `model.detect(...)`:

| Prompt | Call | Result |
|---|---|---|
| Text | `model.detect(image, K, texts=["car", "person"])` | every instance of each category |
| Box, geometric | `model.detect(image, K, boxes=[[x1, y1, x2, y2]], prompt_text="geometric")` | these 2D boxes lifted to 3D, one each |
| Box, exemplar | `model.detect(image, K, boxes=[[x1, y1, x2, y2]], prompt_text="visual")` | all objects similar to the boxed one |
| Point | `model.detect(image, K, points=[[(x, y, 1)]])` | objects at the points (label `1` positive, `0` negative) |

```python
# Open-vocabulary text prompt
names = ["car", "person", "chair"]
det = model.detect(image, K, texts=names, score_threshold=0.3)

# Lift specific 2D boxes to 3D (xyxy pixels)
det_box = model.detect(image, K, boxes=[[100, 200, 300, 400]], prompt_text="geometric")

# Find all visually similar instances
det_vis = model.detect(image, K, boxes=[[100, 200, 300, 400]], prompt_text="visual")

# Point prompts: list of objects, each a list of (x, y, label) tuples
det_pt = model.detect(image, K, points=[[(320, 240, 1), (340, 260, 0)]])
```

### 3. Optional sensor depth (RGB-D)

Pass an aligned `[H, W]` float32 depth map in metres (0 or NaN for invalid pixels) to improve metric depth and box
accuracy:

```python
# depth_m: np.ndarray [H, W] float32, metres (e.g. from LiDAR / RGB-D sensor)
det_rgbd = model.detect(image, K, texts=names, depth=depth_m, score_threshold=0.3)
```

### 4. Outputs and visualization

`det` is a dictionary with:

| Key | Shape | Meaning |
|---|---|---|
| `boxes2d` | `[N, 4]` | 2D bounding boxes `x1, y1, x2, y2` in pixels |
| `center` | `[N, 3]` | 3D box centres in metres, OpenCV camera frame (x right, y down, z forward) |
| `dims` | `[N, 3]` | `[W, H, L]` in metres |
| `R` | `[N, 3, 3]` | rotation from the box frame to the camera frame |
| `scores` | `[N]` | combined detection score (`scores_2d`, `scores_3d` also returned) |
| `class_ids` | `[N]` | integer index into `texts` (0 for box/point prompts) |
| `boxes3d` | `[N, 10]` | 3D boxes in the WildDet3D format (`[x, y, z, w, h, l, qw, qx, qy, qz]`) |
| `intrinsics` | `[3, 3]` | camera intrinsics used (pass to `draw_3d_boxes`) |

Render the projected 3D boxes onto the image with `draw_3d_boxes`:

```python
from wilddet3d.vis.visualize import draw_3d_boxes

draw_3d_boxes(
    image,
    det["boxes3d"],
    det["intrinsics"],
    class_ids=det["class_ids"],
    class_names=names,
    scores_2d=det["scores_2d"],
    scores_3d=det["scores_3d"],
    save_path="detected_3d.jpg",
)
```

### Grounding / 3D detection accuracy

Text-prompted 3D detection on the Omni3D test sets (AP averaged over 3D IoU 0.05 to 0.50, the Omni3D protocol).
Both models were evaluated with the same evaluator and the same ranking (score threshold 0, presence score not
multiplied in, 3D confidence weight 0.5, the default here and in WildDet3D); RGB-D passes the dataset's depth map.

| Model | Input | KITTI | nuScenes | SUNRGBD | Hypersim | ARKitScenes | Objectron | AP |
|---|---|---|---|---|---|---|---|---|
| WildTrack3D | RGB | 33.6 | 26.4 | 40.8 | 15.5 | 62.6 | 57.5 | 32.9 |
| WildDet3D | RGB | 38.6 | 32.0 | 38.4 | 15.4 | 65.2 | 61.0 | 34.2 |
| WildTrack3D | RGB-D | 43.9 | 32.0 | 61.7 | 40.9 | 74.2 | 71.3 | 50.0 |
| WildDet3D | RGB-D | 34.0 | 32.5 | 53.2 | 26.9 | 74.9 | 71.0 | 42.9 |

With depth input WildTrack3D is the stronger image detector, mostly indoors and on KITTI. From RGB alone it is
1.3 AP below WildDet3D, mainly on the outdoor sets (KITTI, nuScenes) and Objectron; if RGB-only detection is all you
need, the [WildDet3D](https://github.com/allenai/WildDet3D) weights remain a good choice, and the `wilddet3d` package
in this repository loads them unchanged (`from wilddet3d import build_model`).

## Draw the tracks

```python
from wilddet3d.tracker import draw_tracks, write_video
write_video("tracked.mp4", draw_tracks(frames, results, K, labels=["cup", "robot arm"]), fps=2)
```

`draw_tracks` returns the frames with masks, projected 3D boxes and each object's depth and size.
`wilddet3d.eval.track3d.visualize.draw_box3d` draws a single box.

## Notes

- **Frame rate.** The model is trained and evaluated at about 2 frames per second. `read_video(path, fps=2)`
  subsamples the video to that rate; a much higher rate is slower and not what the model saw in training.
- **Intrinsics.** Metric size and depth depend on `K`. With a wrong focal length the boxes keep their image
  position but their depth and size scale with the error.
- **Depth input.** `WildTrack3D.track` uses the model's own monocular depth. Sensor depth is supported by the
  evaluation path (`scripts/unified/eval_s2_ckpt.py`, which reads the depth stored with a WT3D-Video file); the
  simple API does not take it yet.
- **Streaming.** `track` is causal: frame `t` only uses frames up to `t`. For a live stream, use the same calls as
  `WildTrack3D.track` does (`encode` and `step` of `wilddet3d.unified.s2.UnifiedStream`) one frame at a time.
- **Prompt on a later frame.** Objects are prompted on the first frame passed to `track`; to start an object later,
  call `track` on the frames from its first appearance.
