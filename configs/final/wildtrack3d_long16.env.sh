# WildTrack3D release model, long-context stage: one epoch on 16-frame clips after the video stage.
#   source configs/final/wildtrack3d_long16.env.sh   (sources wildtrack3d.env.sh first)
#   UNIFIED_INIT=<last video-stage checkpoint> GPUS=8 NODES=2 ... bash scripts/unified/launch_s2.sh RUN_NAME
# Same data, mixture and model; changes: weights-only init from the video stage (fresh optimiser), 16 frames at 2 fps,
# no temporal augmentation, LR 3e-5 (= 3e-4 x 0.1) with the same 100-step warmup and then constant, one epoch.
: "${UNIFIED_INIT:?set UNIFIED_INIT to the last video-stage checkpoint}"
_LONG16_INIT=$UNIFIED_INIT
source "$(dirname "${BASH_SOURCE[0]}")/wildtrack3d.env.sh"
export UNIFIED_INIT=$_LONG16_INIT; unset _LONG16_INIT
unset UNIFIED_READOUT_INIT          # the readout comes from UNIFIED_INIT (READOUT_INIT would overwrite it)
unset UNIFIED_S2_TEMPORAL
export UNIFIED_S2_FRAMES=16 UNIFIED_S2_FPS=2
export EPOCHS=1 LR=3e-5 UNIFIED_CONSTANT_LR=1
export WT3D_TRACKER_CKPT=${WT3D_TRACKER_CKPT:-none}   # the tracker weights are in UNIFIED_INIT
# 16-frame clips on 80 GB GPUs: per-frame checkpointing of the clip loop and the other recomputations (same results)
export UNIFIED_STEP_CKPT=1 UNIFIED_VIT_BLOCK_CKPT=1 UNIFIED_LAZY_NECKS=1 UNIFIED_LINGBOT_FULL_CKPT=1 UNIFIED_MASK_LOSS_RECOMPUTE=1
