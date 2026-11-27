#!/bin/bash
# Dry run on Spark (GB10): 8 train cases x a few optimizer steps for S1 / X1 / X2 / X3 + inference on 4 val cases.
# usage: dryrun_spark.sh <DRY root (data/ + features/ subset)> <OUT dir> <LLM>
set -uo pipefail
ROOT=$1; OUT=$2; LLM=$3
HERE=$(cd "$(dirname "$0")" && pwd)
export PYTHONPATH=$HOME/Desktop/Tony/pylib2
PY=${PY:-$HOME/Desktop/Tony/radar_env/bin/python}
mkdir -p "$OUT"
( while true; do nvidia-smi --query-gpu=timestamp,utilization.gpu,power.draw --format=csv,noheader >> "$OUT/nvsmi.csv"; sleep 10; done ) &
NV=$!
COMMON="--llm $LLM --root $ROOT --train-limit 8 --val-n 4 --micro-bs 2 --grad-accum 1 --epochs 50 --log-every 1 --num-workers 1 --force-gpu --max-len 1536"
nice -n 10 $PY "$HERE/train_tr.py" --stage 1 --arm S1 --out "$OUT/S1" --max-steps 8 $COMMON > "$OUT/S1.log" 2>&1
echo "S1 exit $?"
nice -n 10 $PY "$HERE/train_tr.py" --stage 2 --arm X1 --init "$OUT/S1/final" --out "$OUT/X1" --max-steps 8 $COMMON > "$OUT/X1.log" 2>&1
echo "X1 exit $?"
nice -n 10 $PY "$HERE/train_tr.py" --stage 2 --arm X2 --init "$OUT/S1/final" --out "$OUT/X2" --max-steps 12 --aux-weight 0.5 $COMMON > "$OUT/X2.log" 2>&1
echo "X2 exit $?"
nice -n 10 $PY "$HERE/train_tr.py" --stage 2 --arm X3 --init "$OUT/S1/final" --out "$OUT/X3" --max-steps 12 --aux-weight 0.5 --pos-line-weight 3 $COMMON > "$OUT/X3.log" 2>&1
echo "X3 exit $?"
nice -n 10 $PY "$HERE/infer_tr.py" --llm $LLM --run "$OUT/X3/final" --root "$ROOT" --out "$OUT/gen_val4_X3.jsonl" --aux-out "$OUT/aux_val4_X3.npz" --batch 4 --num-workers 1 --force-gpu > "$OUT/infer.log" 2>&1
echo "infer exit $?"
kill $NV
