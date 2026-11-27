#!/bin/bash
# Arm X1 stage 2 (LoRA r16/a32 + unit tokenizer, 2 epochs) from the shared stage-1 tokenizer <RUNS>/S1/final.
# usage: train_X1.sh <ROOT = token_route data root> <OUT_RUNS dir> <LLM = Lingshu-7B dir> [extra train_tr.py args]
#   env PY (python), MICRO_BS (4), GRAD_ACCUM (4)
set -euo pipefail
ROOT=$1; RUNS=$2; LLM=$3; shift 3
HERE=$(cd "$(dirname "$0")" && pwd)
test -f "$RUNS/S1/final/unit_tokenizer.pt" || { echo "stage 1 not finished: $RUNS/S1/final"; exit 1; }
mkdir -p "$RUNS/X1"
nice -n 10 ${PY:-python} "$HERE/train_tr.py" --stage 2 --arm X1 --llm "$LLM" --root "$ROOT" --init "$RUNS/S1/final" \
  --out "$RUNS/X1" --epochs 2 --micro-bs ${MICRO_BS:-4} --grad-accum ${GRAD_ACCUM:-4} --max-len 1536  "$@" 2>&1 \
  | tee -a "$RUNS/X1/train.log"
