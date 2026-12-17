# WildTrack3D release model: source this file, then launch training / evaluation / demo.
# Training has three stages: image stage (launch_s1.sh), video stage (this file, 8 epochs of 8-frame clips) and a
# one-epoch long-context stage on 16-frame clips (configs/final/wildtrack3d_long16.env.sh). docs/TRAINING.md.
# Architecture and every switch: docs/MODEL.md.
#   train:  source configs/final/wildtrack3d.env.sh && GPUS=8 bash scripts/unified/launch_s2.sh RUN_NAME
#   eval:   source configs/final/wildtrack3d.env.sh && python -m torch.distributed.run --nproc_per_node N \
#             scripts/unified/eval_s2_ckpt.py CKPT OUT_DIR --suite full|fast
# Every switch not set here keeps its code default, which is OFF for all other variants (docs/MODEL.md).
# Workspace holding data/, outputs/ and the pretrained weights (default: the repository root).
WT3D_WORKSPACE=${WT3D_WORKSPACE:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}; export WT3D_WORKSPACE

# --- model -------------------------------------------------------------------------------------------------
export UNIFIED_DEPTH_BACKEND=lingbot          # depth network: LingBot-Depth (metric depth map + latents)
export UNIFIED_LINGBOT_TRAIN=1 UNIFIED_LINGBOT_LR_MULT=${UNIFIED_LINGBOT_LR_MULT:-0.03333} UNIFIED_LINGBOT_FP32=0 \
  UNIFIED_LINGBOT_TRAIN_FRAMES=2 UNIFIED_LATENT_ALIGN=1
export UNIFIED_DETECTOR_FUSION=0              # the 2D tracker (SAM 3.1) never sees depth
export UNIFIED_LINGBOT_READOUT=boxer          # 3D head: per-object query reading frame tokens (Boxer lift readout)
export UNIFIED_READOUT_LATENTS=1              # depth latents added to the frame tokens (zero-init projection)
export UNIFIED_TOKEN_DEPTH=0                  # no raw depth column in the frame tokens
export UNIFIED_DEPTH_TOKENS=1                 # per-patch depth tokens (log depth, validity)
export UNIFIED_DEPTH_QUERY=1                  # depth statistics of the box in the object query
export UNIFIED_DEPTH_ANCHOR=1                 # depth = anchor * exp(residual)
export UNIFIED_MASK_ANCHOR=all                # anchor = median depth inside the predicted mask
export UNIFIED_MASK_COND=both                 # mask-shape embedding in the query + attention bias towards the mask
export UNIFIED_MEM3D=points                   # separate 3D memory: box, appearance and 4 point tokens, last 8 frames

# --- initialisation (image stage S1 + readout probe) --------------------------------------------------------
export UNIFIED_INIT=${UNIFIED_INIT:-$WT3D_WORKSPACE/outputs/unified_s1/runs/s1_lingbot_bs128/2026-10-16_18-48-50/checkpoints/milestones/epoch=11-step=22188.ckpt}
export UNIFIED_READOUT_INIT=${UNIFIED_READOUT_INIT:-$WT3D_WORKSPACE/outputs/unified_s1/runs/dlr_probe_w5/2026-10-10_23-59-25/checkpoints/milestones/epoch=0-step=1000.ckpt}
# full-resolution depth (training targets, and the depth input of the RGB-D evaluation): full_depth/v1 of the data root
export UNIFIED_FULL_DEPTH_ROOT=${UNIFIED_FULL_DEPTH_ROOT:-${WT3D_ROOT:-$WT3D_WORKSPACE/data/wt3d}/full_depth/v1}

# --- video-stage (S2) training recipe ----------------------------------------------------------------------
# One optimiser step = 256 clips = GPUs x NODES x ACCUM (one clip per GPU). The paper model is this recipe with
# EPOCHS=4 and no temporal augmentation (unset UNIFIED_S2_TEMPORAL).
export ACCUM=${ACCUM:-$(( 256 / (${GPUS:-8} * ${NODES:-1}) ))}
export EPOCHS=${EPOCHS:-8} LR=${LR:-3e-4} \
  UNIFIED_WARMUP=1 UNIFIED_WARMUP_STEPS=100 UNIFIED_CONSTANT_LR=0 UNIFIED_HEADS_LR_MULT=1.0 \
  UNIFIED_REL_MOTION_WEIGHT=0.5 UNIFIED_DEPTH_LOSS_WEIGHT=5 \
  UNIFIED_GLOBAL_BATCH=${UNIFIED_GLOBAL_BATCH:-256} UNIFIED_S2_VIDEO_GLOBAL_BATCH=${UNIFIED_S2_VIDEO_GLOBAL_BATCH:-256} \
  UNIFIED_S2_EPOCH_CLIPS=${UNIFIED_S2_EPOCH_CLIPS:-89201}
# 14 training splits (simactor = WildTrack3D Real-to-Sim); the 6D zero-shot sets (DexYCB, HO3D, YCB-V, HO-Cap, Wild6D,
# ROPE) are never trained on. One optimiser step = 256 clips = GPUs x ACCUM x per-GPU batch (paper run: 16 GPUs, ACCUM=16, one clip per GPU).
export UNIFIED_S2_SPLITS=sav/train,ca1m/train,waymo/train,hoi4d/train,adt/train,embodiedscan/train,sailvos3d/train,nuscenes/train,form_hoi/train,oakink2/train,taco/train,droid/train,kubric5d/train,simactor/train
export UNIFIED_S2_DATASET_WEIGHTS=sav=0.30,droid=0.12,kubric5d=0.10,nuscenes=0.10,taco=0.07,form_hoi=0.07,waymo=0.07,ca1m=0.05,oakink2=0.04,embodiedscan=0.03,sailvos3d=0.02,hoi4d=0.02,adt=0.01,simactor=0.05
export UNIFIED_S2_FRAMES=${UNIFIED_S2_FRAMES:-8} UNIFIED_S2_FPS=${UNIFIED_S2_FPS:-2}
# temporal augmentation of the clips: sampling rate drawn from 1 / 1.5 / 2 / 3 / 6 fps, frame-time jitter, reversed
# clips; switched off after epoch 6 (the LR drops at epochs 4 and 6)
export UNIFIED_S2_TEMPORAL=${UNIFIED_S2_TEMPORAL-'fps=1:0.25,1.5:0.15,2:0.35,3:0.15,6:0.1;jitter=0.3;reverse=0.3;until_epoch=6'}

# --- memory (no effect on the result) ----------------------------------------------------------------------
# Recompute activations in the backward pass instead of storing them; outputs and gradients are unchanged
# (tests/test_lift_attn_ckpt.py). Needed on 80 GB GPUs; set to 0 on larger ones to train faster.
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
export UNIFIED_LIFT_ATTN_CKPT=${UNIFIED_LIFT_ATTN_CKPT:-1} UNIFIED_LINGBOT_BLOCK_CKPT=${UNIFIED_LINGBOT_BLOCK_CKPT:-1}
