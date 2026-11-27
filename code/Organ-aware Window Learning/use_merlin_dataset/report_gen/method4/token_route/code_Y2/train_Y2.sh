#!/bin/bash
# Arm Y2 (2026-11-24): X2 recipe with a less lossy unit tokenizer (variant flags in VARG, e.g. "--q-cap 6 --mean-skip
# --max-len 1792"). Own full stage 1 (1 epoch, LLM frozen) -> stage 2 (LoRA r16/a32 + tokenizer, 2 epochs, aux heads at
# layers 14 / 27, AUX_W 0.5, --aux-fx-other neg as X2 in arms.sh).
# usage: train_Y2.sh <ROOT> <OUT_RUNS dir (gets S1/ and Y2/)> <LLM> [extra train_tr.py args for both stages]
#   env PY, MICRO_BS (4), GRAD_ACCUM (4), S1_MICRO_BS / S1_GRAD_ACCUM (stage-1 override, default = MICRO_BS / GRAD_ACCUM), AUX_W (0.5), VARG (tokenizer variant + --max-len)
set -euo pipefail
ROOT=$1; RUNS=$2; LLM=$3; shift 3
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$RUNS/S1" "$RUNS/Y2"
if [ ! -f "$RUNS/S1/final/manifest.json" ]; then
  nice -n 10 ${PY:-python} "$HERE/train_tr.py" --stage 1 --arm S1_Y2 --llm "$LLM" --root "$ROOT" --out "$RUNS/S1" \
    --micro-bs ${S1_MICRO_BS:-${MICRO_BS:-4}} --grad-accum ${S1_GRAD_ACCUM:-${GRAD_ACCUM:-4}} $VARG "$@" 2>&1 | tee -a "$RUNS/S1/train.log"
fi
test -f "$RUNS/S1/final/unit_tokenizer.pt" || { echo "stage 1 not finished: $RUNS/S1/final"; exit 1; }
nice -n 10 ${PY:-python} "$HERE/train_tr.py" --stage 2 --arm Y2 --llm "$LLM" --root "$ROOT" --init "$RUNS/S1/final" \
  --out "$RUNS/Y2" --epochs 2 --micro-bs ${MICRO_BS:-4} --grad-accum ${GRAD_ACCUM:-4} --aux-weight ${AUX_W:-0.5} \
  --aux-layers 14,27 --aux-fx-other neg $VARG "$@" 2>&1 | tee -a "$RUNS/Y2/train.log"
