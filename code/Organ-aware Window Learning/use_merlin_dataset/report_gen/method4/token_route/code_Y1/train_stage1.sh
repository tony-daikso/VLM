#!/bin/bash
# Stage 1 (shared by X1/X2/X3): unit tokenizer only, LLM frozen, plain LM loss, 1 epoch.
# usage: train_stage1.sh <ROOT = token_route data root (data/ + features/)> <OUT_RUNS dir> <LLM = Lingshu-7B dir> [extra train_tr.py args]
#   env PY (python, default python), MICRO_BS (4), GRAD_ACCUM (4)  -> effective batch 16
set -euo pipefail
ROOT=$1; RUNS=$2; LLM=$3; shift 3
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$RUNS/S1"
nice -n 10 ${PY:-python} "$HERE/train_tr.py" --stage 1 --arm S1 --llm "$LLM" --root "$ROOT" --out "$RUNS/S1" \
  --micro-bs ${MICRO_BS:-4} --grad-accum ${GRAD_ACCUM:-4} --max-len 1536 "$@" 2>&1 | tee -a "$RUNS/S1/train.log"
