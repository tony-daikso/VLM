#!/bin/bash
# usage: run_gpu.sh <tag> <python script> [args...]   — logs nvidia-smi every 10 s; waits ONLY on the worker pid, then kills logger.
E=/media/daikso/Tony/CT-rate/owl18/septal_5mm/E_MIL; PY=/home/daikso/miniconda3/envs/radar/bin/python
TAG=$1; shift
T0=$(date +%s)
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader -l 10 > $E/logs/gpu_$TAG.csv 2>/dev/null &
LP=$!
$PY -u "$@" > $E/logs/run_$TAG.log 2>&1 &
TP=$!
wait $TP; RC=$?
kill $LP 2>/dev/null
UT=$(awk -F', ' '{gsub(/ %/,"",$2); s+=$2; n++} END {if(n) printf "%.1f%% (n=%d)", s/n, n}' $E/logs/gpu_$TAG.csv)
echo "$TAG rc=$RC sec=$(( $(date +%s) - T0 )) gpu_util_mean=$UT end=$(date '+%F %T')" >> $E/logs/gpu_done.txt
