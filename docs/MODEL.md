# WildTrack3D model

The model of the paper. All switches are environment variables read by `configs/training/unified_s1.py` and
`unified_s2.py`; the complete set for this model is **`configs/final/wildtrack3d.env.sh`** (source it before training,
evaluation or the demo). Every switch it does not set keeps its code default, which is off for all variants listed at
the end.

| | |
|---|---|
| Checkpoint | [weikaih/WildTrack3D](https://huggingface.co/weikaih/WildTrack3D), `model.ckpt` (model weights only) |
| Initialisation | image-stage checkpoint (`UNIFIED_INIT`) and 3D-head initialisation (`UNIFIED_READOUT_INIT`), both set in the config file |
| Evaluation | `docs/WT3D_BENCHMARK.md`; `scripts/unified/eval_s2_ckpt.py CKPT OUT --suite full\|fast` |

## Architecture

Per frame, for every prompted object:

1. **2D tracker: SAM 3.1, purely 2D** (`UNIFIED_DETECTOR_FUSION=0`). Its own memory (mask features + object
   pointers) is unchanged. Outputs per object: mask `M_t`, presence, 2D box, object pointer. It never sees depth, and
   no 3D output is fed back into it.
2. **Depth network: LingBot-Depth**, trained with LR x0.0333 under bf16 (`UNIFIED_DEPTH_BACKEND=lingbot`,
   `UNIFIED_LINGBOT_TRAIN=1`, `UNIFIED_LINGBOT_TRAIN_FRAMES=2`). Outputs a metric depth map `D_t` (sensor depth is used
   as input when given, else RGB only) and latents, which are resampled onto the centre-padded image
   (`UNIFIED_LATENT_ALIGN=1`).
3. **3D head (Boxer lift readout, `UNIFIED_LINGBOT_READOUT=boxer`)**:
   - frame tokens = tracker image tokens + Plücker rays of `K_t` + LingBot latents (zero-init,
     `UNIFIED_READOUT_LATENTS=1`) + per-patch depth tokens from log depth and validity (`UNIFIED_DEPTH_TOKENS=1`);
     no raw depth column (`UNIFIED_TOKEN_DEPTH=0`);
   - object query = mask box + object pointer + depth statistics of the box (`UNIFIED_DEPTH_QUERY=1`) + 16x16
     mask-shape embedding;
   - **depth anchor**: depth = median of `D_t` inside `M_t` x exp(residual) (`UNIFIED_DEPTH_ANCHOR=1`,
     `UNIFIED_MASK_ANCHOR=all`);
   - query reads the 3D memory (2 cross-attention layers), then the frame tokens (6 layers) with an attention bias
     towards the mask cells (`UNIFIED_MASK_COND=both` = mask-shape embedding + attention bias);
   - box decoder: projected-centre offset, depth residual, log size, 6D rotation, 3D quality.
4. **3D memory** (`UNIFIED_MEM3D=points`, `wilddet3d/unified/memory3d.py`), separate from the tracker's memory.
   Written after every frame where the tracker reports the object present: one box token, one appearance token and
   four point tokens (object pixels back-projected with `D_t`, `K_t`). Holds the last 8 written frames with time gaps;
   the read is zero-initialised. Training replaces the written box by the ground truth with probability 0.5, decaying
   to 0 over the first 30% of the steps. `UNIFIED_MEM3D_EVAL_OFF=1` disables the read at inference (ablation only).

## Training

- **Image stage**: WildDet3D-style image training of the 3D head with the depth network
  (`scripts/unified/launch_s1.sh`).
- **Video stage**: 8 epochs x 89,201 clips of 8 frames at 2 fps, 256 clips per optimiser step, LR 3e-4, 100 warmup
  steps, LR x0.1 after epoch 4 and x0.01 after epoch 6; relative-motion loss weight 0.5, depth loss weight 5
  (`scripts/unified/launch_s2.sh`). Temporal augmentation until epoch 6 (`UNIFIED_S2_TEMPORAL`): each clip's sampling
  rate is drawn from 1 / 1.5 / 2 / 3 / 6 fps (probabilities .25 / .15 / .35 / .15 / .10), frame times are jittered
  (p .3) and clips are reversed (p .3). The paper model is this stage with 4 epochs (LR drops after epochs 2 and 3)
  and no temporal augmentation.
- **Long-context stage**: one epoch on 16-frame clips (2 fps), weights from the video stage with a fresh optimiser,
  LR 3e-5 after the same warmup, then constant; no temporal augmentation
  (`configs/final/wildtrack3d_long16.env.sh`).
  14 training splits with fixed sampling weights:

  | Split key | Dataset | Weight |
  |---|---|---|
  | `sav` | WildTrack3D-SA-V | .30 |
  | `droid` | WildTrack3D-DROID | .12 |
  | `kubric5d` | WildTrack3D-Kubric | .10 |
  | `nuscenes` | nuScenes | .10 |
  | `taco` | TACO | .07 |
  | `form_hoi` | FORM-HOI | .07 |
  | `waymo` | Waymo | .07 |
  | `ca1m` | CA-1M | .05 |
  | `simactor` | WildTrack3D Real-to-Sim | .05 |
  | `oakink2` | OakInk2 | .04 |
  | `embodiedscan` | EmbodiedScan | .03 |
  | `sailvos3d` | SAIL-VOS 3D | .02 |
  | `hoi4d` | HOI4D | .02 |
  | `adt` | Aria Digital Twin | .01 |

  DexYCB, HO3D, YCB-V, HO-Cap, Wild6D and ROPE are never trained on.

## Other switches (code kept, default off, not part of the paper model)

| Switch | Variant |
|---|---|
| `UNIFIED_MEM3D_EVAL_OFF=1` | disables the 3D-memory read at inference (ablation) |
| `UNIFIED_GEO_POINTS=pointnet2` | PointNet++ geometry branch on the current frame |
| `UNIFIED_GEO_MEMORY=1`, `UNIFIED_MEM3D=geo` | geometry memory / point-cloud tokens in the 3D memory |
| `UNIFIED_ROT_PRIOR` | rotation and size as a residual of the previous prediction |
| `UNIFIED_TRACKER3D=pe,ptr` | 3D state inside the 2D tracker's own memory |
| `UNIFIED_MEM3D=summary\|scene` | other 3D-memory designs |
| `UNIFIED_S2_OCCLUDE` | synthetic partial-occlusion training |
| `UNIFIED_DETECTOR_FUSION=1` | depth fused into the 2D tracker's features |
| `UNIFIED_TOKEN_DEPTH=1` | raw depth column in the 3D head's frame tokens |

## Checkpoints of every stage

[weikaih/WildTrack3D](https://huggingface.co/weikaih/WildTrack3D) also has the weights each stage starts from, so a
stage can be trained without running the ones before it. All files hold model weights only.

| File | Stage | Use |
|---|---|---|
| `model.ckpt` | long-context stage (released model) | inference and evaluation |
| `stages/video_stage.ckpt` | video stage, 8 epochs | `UNIFIED_INIT` of the long-context stage |
| `stages/image_stage.ckpt` | image stage, 12 epochs | `UNIFIED_INIT` of the video stage |
| `stages/head_init.ckpt` | initial 3D-head weights | `UNIFIED_READOUT_INIT` of the video stage |

```bash
hf download weikaih/WildTrack3D stages/image_stage.ckpt stages/head_init.ckpt stages/video_stage.ckpt --local-dir ckpt/
export UNIFIED_INIT=ckpt/stages/image_stage.ckpt UNIFIED_READOUT_INIT=ckpt/stages/head_init.ckpt   # video stage
export UNIFIED_INIT=ckpt/stages/video_stage.ckpt                                                    # long-context stage
```
