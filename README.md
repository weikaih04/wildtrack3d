<div align="center">

# WildTrack3D: Metric 3D Tracking in the Wild

<a href="https://weikaih04.github.io/wildtrack3d/" target="_blank"><img alt="Project Page" src="https://img.shields.io/badge/Project-Page-0ea5e9" height="25" /></a>
<a href="https://arxiv.org/abs/2612.12963" target="_blank"><img alt="arXiv" src="https://img.shields.io/badge/arXiv-2612.12963-b31b1b" height="25" /></a>
<a href="https://huggingface.co/weikaih/WildTrack3D" target="_blank"><img alt="HF Model" src="https://img.shields.io/badge/%F0%9F%A4%97%20_Model-WildTrack3D-ffc107?color=ffc107&logoColor=white" height="25" /></a>
<a href="https://huggingface.co/datasets/weikaih/WildTrack3D-2M" target="_blank"><img alt="HF Data" src="https://img.shields.io/badge/%F0%9F%A4%97%20_Data-WildTrack3D--2M-ffc107?color=ffc107&logoColor=white" height="25" /></a>
<a href="https://huggingface.co/spaces/weikaih/WildTrack3D" target="_blank"><img alt="HF Demo" src="https://img.shields.io/badge/%F0%9F%A4%97%20_Demo-WildTrack3D-ffc107?color=ffc107&logoColor=white" height="25" /></a>
<a href="https://huggingface.co/collections/weikaih/wildtrack3d" target="_blank"><img alt="HF Collection" src="https://img.shields.io/badge/%F0%9F%A4%97%20_Collection-WildTrack3D-ffc107?color=ffc107&logoColor=white" height="25" /></a>

<br><br>

<a href="https://weikaih04.github.io/wildtrack3d/assets/videos/wildtrack3d_release_video.mp4" target="_blank">
  <img src="assets/release_video.jpg" alt="Watch the WildTrack3D release video" width="100%"/>
</a>

</div>

Draw a 2D box on an object in the first frame of an ordinary RGB video. WildTrack3D follows it and returns, for every
frame, its mask and a **metric 3D box** (centre, size and rotation, in metres). The same weights also detect objects
in 3D in a **single image** from text, box or point prompts. A depth map from a sensor is optional.

> **Coming from [WildDet3D](https://github.com/allenai/WildDet3D)?** WildDet3D is continued here: new versions of the
> image model are released in this repository, and the `wilddet3d` package keeps its prompt interface.

## Quick start

```bash
git clone --recurse-submodules https://github.com/weikaih04/wildtrack3d.git && cd wildtrack3d
conda create -n wildtrack3d python=3.11 -y && conda activate wildtrack3d
pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
pip install vis4d==1.0.0 --no-deps && pip install -r requirements.txt -r requirements-video.txt
hf download weikaih/WildTrack3D model.ckpt --local-dir ckpt/
```

```python
import numpy as np
from wilddet3d.tracker import WildTrack3D, default_intrinsics, draw_tracks, read_video, write_video

model = WildTrack3D.from_checkpoint("ckpt/model.ckpt")

# Track in 3D: one xyxy box per object on the first frame
frames = read_video("video.mp4", fps=2)
K = default_intrinsics(*frames[0].shape[:2])          # or your own 3x3 intrinsics
results = model.track(frames, np.array([[410, 220, 630, 540]]), K)
write_video("tracked.mp4", draw_tracks(frames, results, K), fps=2)

# Detect in 3D in one image, prompted by text
det = model.detect(frames[0], K, texts=["person", "chair"])
```

Each `results[t]` holds `score`, `masks`, `center` (metres, OpenCV camera frame), `dims` (W, H, L in metres) and `R`
for every object. Box, point and visual-exemplar prompts, depth input and streaming are in
[docs/INFERENCE.md](docs/INFERENCE.md). To run the demo locally: `bash demo/wildtrack3d/run_demo.sh ckpt/model.ckpt 7860`.

<details>
<summary>Optional installs (Omni3D evaluation, training)</summary>

```bash
python3 scripts/setup_third_party.py      # checks the pinned third_party/sam3 and third_party/lingbot_depth

# Omni3D detection evaluation: the 3D IoU CUDA extension (needs nvcc)
pip install git+https://github.com/SysCV/vis4d_cuda_ops.git --no-build-isolation --no-cache-dir

# Training: MoGe loss helpers, at the revision the code was written for
git clone https://github.com/microsoft/moge.git third_party/moge
git -C third_party/moge checkout d7090768d8b88692a1c7ba57a68a80c8a3aefb96
```

Before evaluation or training: `export PYTHONPATH=$(pwd):$PYTHONPATH && source configs/final/wildtrack3d.env.sh`.
Data, outputs and pretrained weights are looked up under `$WT3D_WORKSPACE` (default: the repository root).

</details>

## Results

**3D tracking** on the WT3D benchmark: 3D AUC over 11 datasets and 7,625 videos; "unseen" datasets were never used in
training.

| Input | Method | Seen (7) | Unseen (4) | All (11) |
|---|---|---:|---:|---:|
| RGB | SAM 3.1 + WildDet3D (per frame) | 10.9 | 25.5 | 16.2 |
| RGB | WildTrack3D (paper) | 25.4 | 31.3 | 27.5 |
| RGB | **WildTrack3D (released)** | **28.6** | **34.3** | **30.7** |
| RGB-D | SAM 3.1 + depth lifting | 26.6 | 30.5 | 28.0 |
| RGB-D | WildTrack3D (paper) | 37.4 | 49.0 | 41.6 |
| RGB-D | **WildTrack3D (released)** | **39.1** | **51.1** | **43.5** |

**3D detection** on the 6 Omni3D test sets, text prompts, same checkpoint: **50.0 AP** with depth input (WildDet3D
42.9) and 32.9 AP from RGB alone (WildDet3D 34.2).

<details>
<summary>Per-dataset numbers and all baselines</summary>

Tracking, WildTrack3D (released), 3D AUC:

| Input | HOI4D | CA-1M | EmbodiedScan | ADT | SAIL-VOS 3D | nuScenes | Waymo | Objectron | ARKitScenes | Argoverse 2 | DynOPETs |
|---|---|---|---|---|---|---|---|---|---|---|---|
| RGB | 74.6 | 13.8 | 25.2 | 12.0 | 18.2 | 32.0 | 24.2 | 63.5 | 35.8 | 9.6 | 28.4 |
| RGB-D | 89.2 | 25.2 | 38.2 | 18.5 | 33.9 | 39.8 | 28.7 | 63.5 | 41.1 | 12.8 | 87.0 |

Objectron has no depth maps, so both settings run on RGB there. SA-V (pseudo ground truth, not in the means): 28.6 RGB,
62.3 RGB-D. Other baselines: SAM 3.1 + MoGe-2 lifting 13.1 (RGB), SAM 3.1 + WildDet3D 19.9 (RGB-D).

Detection, AP over 3D IoU 0.05 to 0.50, same evaluator and ranking for both models:

| Model | Input | KITTI | nuScenes | SUNRGBD | Hypersim | ARKitScenes | Objectron | AP |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| WildDet3D | RGB | 38.6 | 32.0 | 38.4 | 15.4 | 65.2 | 61.0 | 34.2 |
| WildTrack3D | RGB | 33.6 | 26.4 | 40.8 | 15.5 | 62.6 | 57.5 | 32.9 |
| WildDet3D | RGB-D | 34.0 | 32.5 | 53.2 | 26.9 | 74.9 | 71.0 | 42.9 |
| WildTrack3D | RGB-D | **43.9** | 32.0 | **61.7** | **40.9** | 74.2 | **71.3** | **50.0** |

For RGB-only detection the `wilddet3d` package also loads the WildDet3D weights unchanged (`from wilddet3d import build_model`).

</details>

## Models and data

| | |
|---|---|
| [**weikaih/WildTrack3D**](https://huggingface.co/weikaih/WildTrack3D) | `model.ckpt` (released model) and the checkpoint of every training stage in `stages/` |
| [**WildTrack3D-2M**](https://huggingface.co/datasets/weikaih/WildTrack3D-2M) | 238K videos, 2.29M metric 3D object tracks, depth; our four new datasets and six converted ones |
| [**WildTrack3D-2M-Waymo**](https://huggingface.co/datasets/weikaih/WildTrack3D-2M-Waymo) | converted Waymo annotations, for registered Waymo users |
| [**Demo**](https://huggingface.co/spaces/weikaih/WildTrack3D) | track a video or detect objects in an image in the browser |

CA-1M, SAIL-VOS 3D and Aria Digital Twin cannot be redistributed; their conversion scripts are in `scripts/data_prep/`
([docs/VIDEO_DATA.md](docs/VIDEO_DATA.md)).

## Documentation

| | |
|---|---|
| [Inference](docs/INFERENCE.md) | prompts, camera intrinsics, depth input, streaming |
| [Evaluation](docs/EVALUATION.md) | WT3D benchmark and Omni3D commands |
| [Training](docs/TRAINING.md) | the three training stages, starting from the released checkpoints |
| [Video data](docs/VIDEO_DATA.md) / [Image data](docs/IMAGE_DATA.md) | downloading and converting every source |
| [Benchmark](docs/WT3D_BENCHMARK.md) / [Data format](docs/WT3D_FORMAT.md) | protocol, splits, metric; the WT3D-Video format |
| [Model](docs/MODEL.md) | architecture and every switch |

## Citation

```bibtex
@article{huang2026wildtrack3d,
  title   = {WildTrack3D: Metric 3D Tracking in the Wild},
  author  = {Huang, Weikai and Zhang, Jieyu and Li, Sijun and Wen, Bowen and Wu, Baicheng and Zhang, Gehao and
             Hariharan, Bharath and Ren, Zhongzheng and Krishna, Ranjay},
  journal = {arXiv preprint arXiv:2612.12963},
  year    = {2026}
}
```

## Acknowledgements

WildTrack3D builds on [WildDet3D](https://github.com/allenai/WildDet3D), [SAM 3](https://github.com/facebookresearch/sam3),
[LingBot-Depth](https://github.com/Robbyant/lingbot-depth) and [Vis4D](https://github.com/SysCV/vis4d).
License: see [LICENSE](LICENSE).
