#!/bin/bash
# Unified S1 (image pre-training) on one 8-GPU node. usage: launch_s1.sh RUN_NAME
# Env: GPUS (8 per node), NODES (1; >1: run once per node with MASTER_ADDR, MASTER_PORT, NODE_RANK, RUN_TIMESTAMP), EPOCHS (12), SPG samples/GPU (4), WORKERS (6), LR (1e-4), ACCUM (1), MAX_STEPS (-1),
#      CKPT_STEPS (2000), MINI (0), RESUME (Lightning ckpt), VALIDATE (1: evaluation only).
set -euo pipefail
REPO=${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}   # REPO: the checkout to run from
R=${WT3D_WORKSPACE:-$REPO}                                           # workspace: data/, outputs/, pretrained weights
PY=${PYTHON:-$([ -x "$R/.venv-sam31/bin/python" ] && echo "$R/.venv-sam31/bin/python" || echo python)}
EXTRA=""; for d in .vis4d-cuda-ops .geocalib-deps .optional-depth-deps .wilddet3d-deps; do [ -d "$R/$d" ] && EXTRA="$EXTRA:$R/$d"; done   # optional local dependency folders
export UNIFIED_RUN=$1 UNIFIED_GPUS=$(( ${GPUS:-8} * ${NODES:-1} ))
export UNIFIED_EPOCHS=${EPOCHS:-12} UNIFIED_SAMPLES_PER_GPU=${SPG:-4} UNIFIED_WORKERS=${WORKERS:-6}
export UNIFIED_LR=${LR:-1e-4} UNIFIED_ACCUMULATE=${ACCUM:-1} UNIFIED_MAX_STEPS=${MAX_STEPS:--1}
export UNIFIED_EVAL_EVERY_EPOCHS=${EVAL_EVERY:-2} UNIFIED_LOG_EVERY=${LOG_EVERY:-20}
export UNIFIED_CKPT_STEPS=${CKPT_STEPS:-2000} UNIFIED_MINI=${MINI:-0} UNIFIED_BACKBONE_TRAIN_BLOCKS=${BB_BLOCKS:-4}
export PYTHONPATH=$REPO:$REPO/third_party/sam3$EXTRA${PYTHONPATH:+:$PYTHONPATH}
# one output directory for all ranks and nodes (multi-node: pass the same RUN_TIMESTAMP to every node)
export WILDTRACK_RUN_TIMESTAMP=${RUN_TIMESTAMP:-$(date +%Y-%m-%d_%H-%M-%S)}
export OMP_NUM_THREADS=4 WILDDET3D_SAMPLE_CACHE=${SAMPLE_CACHE:-$R/outputs/unified_s1/sample_cache}
export WT3D_WORKSPACE=$R
cd $REPO   # data/ -> WildDet3D layout
exec $PY tools/train_video.py --config configs.training.unified_s1 --gpus ${GPUS:-8} --nodes ${NODES:-1} ${RESUME:+--resume $RESUME} ${VALIDATE:+--validate}
