#!/bin/bash
# usage: run_gpu.sh <tag> <python script> [args...] — logs nvidia-smi util every 10 s; waits only on the worker pid.
E=$HOME/Desktop/Tony/lung_opacity_5mm/E_MIL; PY=$HOME/Desktop/Tony/radar_env/bin/python
TAG=$1; shift
T0=$(date +%s)
nvidia-smi --query-gpu=timestamp,utilization.gpu --format=csv,noheader -l 10 > $E/logs/gpu_$TAG.csv 2>/dev/null &
LP=$!
OMP_NUM_THREADS=4 nice -n 5 $PY -u "$@" > $E/logs/run_$TAG.log 2>&1 &
TP=$!
wait $TP; RC=$?
kill $LP 2>/dev/null
UT=$(awk -F', ' '{gsub(/ %/,"",$2); s+=$2; n++} END {if(n) printf "%.1f%% (n=%d)", s/n, n}' $E/logs/gpu_$TAG.csv)
echo "$TAG rc=$RC sec=$(( $(date +%s) - T0 )) gpu_util_mean=$UT end=$(date '+%F %T')" >> $E/logs/gpu_done.txt
