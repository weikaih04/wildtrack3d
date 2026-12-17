# Training

Three stages. They read their switches from environment variables; `configs/final/wildtrack3d.env.sh` holds the
values of the released model and [MODEL.md](MODEL.md) explains them.

| Stage | Config | Launcher | Trains |
|---|---|---|---|
| Image | `configs/training/unified_s1.py` | `scripts/unified/launch_s1.sh` | the 3D head on single images |
| Video | `configs/training/unified_s2.py` | `scripts/unified/launch_s2.sh` | tracking in 3D on video clips, with a share of image steps |
| Long context | same, with `configs/final/wildtrack3d_long16.env.sh` | `scripts/unified/launch_s2.sh` | one epoch on 16-frame clips |

## Data

- **Image stage**: the image datasets of WildDet3D under `data/`, in the WildDet3D layout
  ([TRAINING_DATA.md](IMAGE_DATA.md) describes how to prepare them).
- **Video stage**: training splits in the WT3D-Video format under `$WT3D_ROOT/wt3d_v1/<dataset>/train`
  ([WT3D_FORMAT.md](WT3D_FORMAT.md)); [VIDEO_DATA.md](VIDEO_DATA.md) says how to get each dataset. The splits and their sampling weights are `UNIFIED_S2_SPLITS` and
  `UNIFIED_S2_DATASET_WEIGHTS` in the config file.
- Benchmark videos never enter training: the loader drops every video listed in
  `$WT3D_ROOT/heldout_registry.json`.

## Before training

- **MoGe loss helpers** at the revision the code was written for (newer revisions changed the loss signatures):

  ```bash
  git clone https://github.com/microsoft/moge.git third_party/moge
  git -C third_party/moge checkout d7090768d8b88692a1c7ba57a68a80c8a3aefb96
  ```

- **SAM 3.1 checkpoint**: `sam3.1_multiplex.pt` from [facebook/sam3.1](https://huggingface.co/facebook/sam3.1)
  (access on request), at `$WT3D_WORKSPACE/sam3.1-training/checkpoints/sam3.1_multiplex.pt` or wherever
  `WT3D_SAM31_CKPT` points.
- **Image datasets**: the video stage also builds the image task (15% of its steps are image steps), so the image
  datasets of [IMAGE_DATA.md](IMAGE_DATA.md) must be under `data/` for the video and long-context stages too, not
  only for the image stage.
- **Video data**: `$WT3D_ROOT` with `heldout_registry.json` and `wt3d_v1/` ([VIDEO_DATA.md](VIDEO_DATA.md)), and
  `UNIFIED_FULL_DEPTH_ROOT=$WT3D_ROOT/full_depth/v1`.

### Starting from the released checkpoints

The image stage of the paper starts from SAM 3.1 and our mask-memory tracker. The tracker checkpoint is not
released separately: `stages/image_stage.ckpt` already contains it. To train the video stage from the released
image-stage weights, tell the builder that the tracker comes with the initial checkpoint:

```bash
hf download weikaih/WildTrack3D stages/image_stage.ckpt stages/head_init.ckpt --local-dir ckpt/
export UNIFIED_INIT=ckpt/stages/image_stage.ckpt UNIFIED_READOUT_INIT=ckpt/stages/head_init.ckpt
export WT3D_TRACKER_CKPT=none
source configs/final/wildtrack3d.env.sh
GPUS=8 NODES=2 bash scripts/unified/launch_s2.sh RUN_NAME
```

To train on fewer datasets, set `UNIFIED_S2_SPLITS` and `UNIFIED_S2_DATASET_WEIGHTS` after sourcing the env file
(it sets both).

## Image stage

Starts from SAM 3.1 (`WT3D_SAM31_CKPT`), the mask-memory tracker (`WT3D_TRACKER_CKPT`) and LingBot-Depth
(downloaded on first use).

```bash
bash scripts/unified/launch_s1.sh RUN_NAME          # one node, 8 GPUs
```

The tracker initialisation is not released as a separate file; the tracker weights after this stage are part of
`stages/image_stage.ckpt`, the starting point of the video stage.

## Video stage

```bash
source configs/final/wildtrack3d.env.sh
GPUS=8 NODES=2 bash scripts/unified/launch_s2.sh RUN_NAME   # UNIFIED_INIT = the image-stage checkpoint
```

8 epochs of 89,201 clips (8 frames at 2 fps), learning rate 3e-4, 256 clips per optimiser step, temporal augmentation
until epoch 6. The 256 clips are `GPUs x NODES x ACCUM` with one clip per GPU; the env file sets `ACCUM` from `GPUS`
and `NODES`. On 80 GB GPUs keep the two memory switches of the env file on (`UNIFIED_LIFT_ATTN_CKPT`,
`UNIFIED_LINGBOT_BLOCK_CKPT`): they recompute activations in the backward pass and do not change the result.

The paper model is this stage with `EPOCHS=4` and `unset UNIFIED_S2_TEMPORAL`.

## Long-context stage

```bash
UNIFIED_INIT=<last video-stage checkpoint> source configs/final/wildtrack3d_long16.env.sh
GPUS=8 NODES=2 bash scripts/unified/launch_s2.sh RUN_NAME
```

One epoch on 16-frame clips at 2 fps, weights only from the video stage (fresh optimiser), LR 3e-5 after a 100-step
warmup, then constant. To fit 16 frames on 80 GB GPUs the env file turns on per-frame checkpointing of the clip loop
and the other recomputation switches; they do not change the result (`tests/test_step_checkpoint.py`,
`tests/test_lingbot_full_ckpt.py`, `tests/test_mask_loss_recompute.py`). The released model was trained on 16 H100.

Runs are written to `$WT3D_WORKSPACE/outputs/unified_s2/runs/RUN_NAME/<timestamp>/` (override with `WORK_DIR`).
After every epoch the fast benchmark suite is evaluated. The WT3D video data is read from
`$WT3D_ROOT` (default `data/wt3d` under the workspace).

## Launcher variables

| Variable | Default | Meaning |
|---|---|---|
| `GPUS` | 8 | GPUs per node |
| `NODES` | 1 | number of nodes; run the launcher once per node with `MASTER_ADDR`, `MASTER_PORT`, `NODE_RANK` and the same `RUN_TIMESTAMP` |
| `EPOCHS`, `LR`, `ACCUM` | from the config file | schedule |
| `WORKERS` | 6 | data-loader workers per GPU |
| `CKPT_STEPS` | 2000 | steps between step checkpoints |
| `RESUME` | | checkpoint to resume from |
| `VALIDATE` | | `1`: evaluation only |
| `PYTHON` | `python` | interpreter |

## Evaluate a checkpoint

See [EVALUATION.md](EVALUATION.md).
