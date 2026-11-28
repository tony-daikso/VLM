#!/bin/bash
# Backend RemoteStage command (host vision_ctrate). usage: vision.sh STAGE REMOTE_JOB_DIR [DATASET]
# runs in the radar env on the CT-rate 3080; logs -> <job>/work/logs/, contract files -> <job>/out/
set -euo pipefail
STAGE=$1; JOB=$2; DS=${3:-}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /media/daikso/Tony/owl_live/code
exec nice -n 5 ~/miniconda3/envs/radar/bin/python -W ignore stage_cli.py "$STAGE" "$JOB" --dataset "$DS"
