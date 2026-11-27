#!/bin/bash
# Arm Y1 = X2 (LoRA r16/a32 + unit tokenizer, aux heads 14/27 x 0.5, 2 epochs, from <RUNS>/S1/final) with the
# "unit list first" target: "Abnormal units: <units (disease)>; ..." + "Report:" + report (tr_data.unit_list_line,
# built from the X2 aux labels with --aux-fx-other neg). max-len 1664 (list adds <= ~130 tokens; leak_check_Y1.py).
# usage: train_Y1.sh <ROOT = token_route data root> <OUT_RUNS dir> <LLM = Lingshu-7B dir> [extra train_tr.py args]
#   env PY (python), MICRO_BS (4), GRAD_ACCUM (4), AUX_W (0.5), Y1_OUT (Y1)
set -euo pipefail
ROOT=$1; RUNS=$2; LLM=$3; shift 3
HERE=$(cd "$(dirname "$0")" && pwd)
O=${Y1_OUT:-Y1}
test -f "$RUNS/S1/final/unit_tokenizer.pt" || { echo "stage 1 not finished: $RUNS/S1/final"; exit 1; }
mkdir -p "$RUNS/$O"
nice -n 10 ${PY:-python} "$HERE/train_tr.py" --stage 2 --arm Y1 --llm "$LLM" --root "$ROOT" --init "$RUNS/S1/final" \
  --out "$RUNS/$O" --epochs 2 --micro-bs ${MICRO_BS:-4} --grad-accum ${GRAD_ACCUM:-4} --max-len 1664 \
  --aux-weight ${AUX_W:-0.5} --aux-layers 14,27 --aux-fx-other neg --target-prefix unitlist "$@" 2>&1 \
  | tee -a "$RUNS/$O/train.log"
