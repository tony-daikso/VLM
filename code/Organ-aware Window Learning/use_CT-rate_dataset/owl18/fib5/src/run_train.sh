#!/bin/bash
# usage: run_train.sh <root> <python> <tag> <fib5_train.py args...>
# GPU logger is our own child; we wait ONLY on the python pid (never a bare wait), then stop the logger.
R=$1; PY=$2; TAG=$3; shift 3
T0=$(date +%s)
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader -l 30 > $R/logs/gpu_$TAG.csv 2>/dev/null &
LP=$!
$PY $R/src/fib5_train.py --root $R "$@" > $R/logs/train_$TAG.log 2>&1 &
TP=$!
wait $TP; RC=$?
kill $LP 2>/dev/null
UT=$(awk -F', ' '{gsub(/ %/,"",$2); s+=$2; n++} END {if(n) printf "%.1f%% (n=%d)", s/n, n}' $R/logs/gpu_$TAG.csv)
echo "$TAG rc=$RC sec=$(( $(date +%s) - T0 )) gpu_util_mean=$UT end=$(date '+%F %T')" >> $R/logs/train_done.txt
