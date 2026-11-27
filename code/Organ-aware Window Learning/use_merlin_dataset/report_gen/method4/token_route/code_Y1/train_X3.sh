#!/bin/bash
# Arm X3 stage 2 (LoRA r16/a32 + unit tokenizer, 2 epochs) from the shared stage-1 tokenizer <RUNS>/S1/final.
# usage: train_X3.sh <ROOT = token_route data root> <OUT_RUNS dir> <LLM = Lingshu-7B dir> [extra train_tr.py args]
#   env PY (python), MICRO_BS (4), GRAD_ACCUM (4), AUX_W (0.5)
set -euo pipefail
ROOT=$1; RUNS=$2; LLM=$3; shift 3
HERE=$(cd "$(dirname "$0")" && pwd)
test -f "$RUNS/S1/final/unit_tokenizer.pt" || { echo "stage 1 not finished: $RUNS/S1/final"; exit 1; }
mkdir -p "$RUNS/X3"
nice -n 10 ${PY:-python} "$HERE/train_tr.py" --stage 2 --arm X3 --llm "$LLM" --root "$ROOT" --init "$RUNS/S1/final" \
  --out "$RUNS/X3" --epochs 2 --micro-bs ${MICRO_BS:-4} --grad-accum ${GRAD_ACCUM:-4} --max-len 1536 --aux-weight ${AUX_W:-0.5} --aux-layers 14,27 --pos-line-weight 3 "$@" 2>&1 \
  | tee -a "$RUNS/X3/train.log"
