#!/bin/bash
# U3 (all5mm): train the 5 RADAR base models (lin_gate, mlp_gate, shared_mlp, organ_attn, xgb) on one feature h5.
# usage: bash src/run_u3.sh <feature.h5> <out_dir> [ref_dir_for_comparison]
# run from the U3 folder on Spark (~/Desktop/Tony/all5mm/heads/U3_radar_base). 4 GPU jobs + xgb (CPU, nthread 8) in parallel.
set -u
cd "$(dirname "$0")/.."
H5=$1; OUT=$2; REF=${3:-}
PY=~/Desktop/Tony/radar_env/bin/python
export U3_H5=$H5 U3_OUT=$OUT U3_SPLIT=$PWD/data/split_traindev.csv U3_LABELS=$PWD/data/labels_disease18.csv \
       U3_REF_ORGANS=$PWD/data/baseline_organ_gate/model_full.pt PYTHONPATH=$PWD/src:$PWD/pylib
mkdir -p "$OUT/logs"
echo "start $(date -Is) h5=$H5" > "$OUT/logs/RUNNING"
T0=$(date +%s)
$PY src/radar_models.py lingate              > "$OUT/logs/lin_gate.log" 2>&1 & p1=$!
$PY src/radar_models.py nn --exp mlp_gate    > "$OUT/logs/mlp_gate.log" 2>&1 & p2=$!
$PY src/radar_models.py nn --exp shared_mlp  > "$OUT/logs/shared_mlp.log" 2>&1 & p3=$!
$PY src/radar_models.py nn --exp organ_attn  > "$OUT/logs/organ_attn.log" 2>&1 & p4=$!
$PY src/radar_models.py xgb                  > "$OUT/logs/xgb.log" 2>&1 & p5=$!
rc=0
for p in $p1 $p2 $p3 $p4 $p5; do wait $p || rc=$((rc+1)); done
EVAL_REF=""; [ -n "$REF" ] && EVAL_REF="--ref $REF"
$PY src/u3_eval.py --out "$OUT" $EVAL_REF > "$OUT/logs/eval.log" 2>&1 || rc=$((rc+1))
echo "{\"failed_jobs\": $rc, \"sec\": $(( $(date +%s) - T0 )), \"h5\": \"$H5\", \"end\": \"$(date -Is)\"}" > "$OUT/logs/DONE.json"
rm -f "$OUT/logs/RUNNING"
