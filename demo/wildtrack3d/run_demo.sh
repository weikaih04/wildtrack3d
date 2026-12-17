#!/bin/bash
# WildTrack3D Gradio demo on one GPU with the final model switches (= configs/final/wildtrack3d.env.sh, docs/MODEL.md).
# usage: bash demo/wildtrack3d/run_demo.sh CKPT [PORT] [extra app.py args, e.g. --selftest DIR]
set -euo pipefail
REPO=$(cd "$(dirname "$0")/../.." && pwd)
R=${WT3D_WORKSPACE:-$REPO}   # workspace: data/, outputs/, pretrained weights
PY=${PYTHON:-$([ -x "$R/.venv-sam31/bin/python" ] && echo "$R/.venv-sam31/bin/python" || echo python)}
EXTRA=""; for d in .vis4d-cuda-ops .geocalib-deps .optional-depth-deps .wilddet3d-deps; do [ -d "$R/$d" ] && EXTRA="$EXTRA:$R/$d"; done
CKPT=$1; PORT=${2:-7860}; shift; [ $# -gt 0 ] && shift
export UNIFIED_DEPTH_BACKEND=lingbot UNIFIED_LINGBOT_TRAIN=1 UNIFIED_LINGBOT_FP32=0
export UNIFIED_INIT=$R/outputs/unified_s1/runs/s1_lingbot_bs128/2026-10-16_18-48-50/checkpoints/milestones/epoch=11-step=22188.ckpt
export UNIFIED_READOUT_INIT=$R/outputs/unified_s1/runs/dlr_probe_w5/2026-10-10_23-59-25/checkpoints/milestones/epoch=0-step=1000.ckpt
export UNIFIED_LINGBOT_READOUT=boxer UNIFIED_READOUT_LATENTS=1 UNIFIED_DEPTH_TOKENS=1 UNIFIED_DEPTH_QUERY=1 \
  UNIFIED_TOKEN_DEPTH=0 UNIFIED_DETECTOR_FUSION=0 UNIFIED_DEPTH_ANCHOR=1 UNIFIED_MASK_ANCHOR=all UNIFIED_MASK_COND=both \
  UNIFIED_MEM3D=points UNIFIED_LATENT_ALIGN=1 UNIFIED_LINGBOT_TRAIN_FRAMES=2
export UNIFIED_RUN=demo UNIFIED_GPUS=1 UNIFIED_WORK_DIR=${TMPDIR:-/tmp}/wt3d_demo_work
export PYTHONPATH=$REPO:$REPO/third_party/sam3$EXTRA${PYTHONPATH:+:$PYTHONPATH}
export WT3D_DEMO_DEPS=$R/.demo-deps GRADIO_ANALYTICS_ENABLED=False
cd $REPO
export WT3D_WORKSPACE=$R
exec $PY demo/wildtrack3d/app.py "$CKPT" --port "$PORT" "$@"
