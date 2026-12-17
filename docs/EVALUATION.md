# Evaluation

The protocol (splits, prompt rule, metric, groups) is defined in [WT3D_BENCHMARK.md](WT3D_BENCHMARK.md); the data
format in [WT3D_FORMAT.md](WT3D_FORMAT.md). This page is about running it.

## Setup

```bash
export PYTHONPATH=$(pwd):$PYTHONPATH
export WT3D_ROOT=/path/to/wt3d            # default: $WT3D_WORKSPACE/data/wt3d
source configs/final/wildtrack3d.env.sh
```

`$WT3D_ROOT/wt3d_v1/<dataset>/<split>/` holds one benchmark split in the WT3D-Video format, and `$WT3D_ROOT/media/`
the videos its files point to ([VIDEO_DATA.md](VIDEO_DATA.md)).

Evaluation needs the checkpoint and `$WT3D_ROOT` only. The model is built from the checkpoint alone
(`WT3D_MODEL_ONLY=1`, set by the script): no image datasets, no SAM 3.1 checkpoint, no training workspace.

**Depth input.** In the RGB-D rows the model reads the full-resolution depth of each video from
`UNIFIED_FULL_DEPTH_ROOT`, by default `$WT3D_ROOT/full_depth/v1` (set `WT3D_ROOT` before sourcing the file, or export
the variable yourself). A split that has no folder there is evaluated from RGB alone, and the script prints a
warning. The data repository has full-resolution depth for the benchmark splits of `sav`, `kubric5d`, `simactor`,
`hoi4d` and `nuscenes`; for the splits you convert yourself, write it during conversion
([VIDEO_DATA.md](VIDEO_DATA.md#full-resolution-depth)).

## Run

```bash
# full benchmark, with depth where the dataset provides it (RGB-D rows of the paper)
python -m torch.distributed.run --nproc_per_node 8 scripts/unified/eval_s2_ckpt.py CKPT OUT_DIR --suite full

# RGB only
python -m torch.distributed.run --nproc_per_node 8 scripts/unified/eval_s2_ckpt.py CKPT OUT_DIR --suite full --no-depth

# chosen splits; split:N caps a split at N videos
python -m torch.distributed.run --nproc_per_node 8 scripts/unified/eval_s2_ckpt.py CKPT OUT_DIR --splits hoi4d/val,sav/test
```

| Option | Meaning |
|---|---|
| `--suite full` | every video of every benchmark split; the numbers of the paper |
| `--suite fast` | the same splits with a cap per split; for model selection only |
| `--splits a,b` | chosen splits, relative to `$WT3D_ROOT/wt3d_v1` |
| `--no-depth` | never give the model sensor depth |

Predictions are written per video, so an interrupted run continues where it stopped. Any number of GPUs works;
the videos are shared out over the processes.

## Output

`OUT_DIR/video_eval/epoch_<k>/report.json`:

| Key | Content |
|---|---|
| `datasets[split]` | metrics of one split: `AUC` (3D AUC), `AUC_given_2D`, 2D tracking and temporal metrics |
| `groups` | means over the seen and the unseen datasets |
| `failures` | videos that could not be predicted (empty in a clean run) |

The predictions are next to the report, one file per video.

## Other scripts

`scripts/eval/` has the single steps (prediction of one split, scoring CLI, statistics, visual comparison); see
its [README](../scripts/eval/README.md). Scoring alone needs no GPU:

```bash
python -m wilddet3d.eval.track3d.cli --gt $WT3D_ROOT/wt3d_v1/hoi4d/val --pred PRED_DIR --out report.json --frame-stride auto
```

## 3D Detection (Omni3D)

To reproduce the text-prompted 3D detection numbers on the 6 Omni3D test sets (KITTI, nuScenes, SUNRGBD, Hypersim,
ARKitScenes, Objectron; AP over 3D IoU 0.05 to 0.50):

1. Install the 3D IoU CUDA extension (`vis4d_cuda_ops`, see the Installation section of `README.md`).
2. Prepare the Omni3D test data under `data/omni3d/` ([IMAGE_DATA.md](IMAGE_DATA.md)).
3. Run the image-stage validation loop with `VALIDATE=1`:

```bash
export PYTHONPATH=$(pwd):$PYTHONPATH
source configs/final/wildtrack3d.env.sh
unset UNIFIED_READOUT_INIT                         # keep the readout from UNIFIED_INIT

WT3D_TRACKER_CKPT=none \
UNIFIED_INIT=ckpt/model.ckpt \
UNIFIED_EVAL_DEPTH_MODES=rgb,depth \
VALIDATE=1 GPUS=8 \
bash scripts/unified/launch_s1.sh eval_omni3d
```

Set `UNIFIED_EVAL_DEPTH_MODES=rgb` or `depth` to run only one modality. The default ranking matches the released
WildDet3D (`UNIFIED_EVAL_SCORE_THR=0.0`, `UNIFIED_EVAL_PRESENCE=0`, `WILDDET3D_CONF_WEIGHT=0.5`).
