#!/bin/bash
# usage: run_train.sh <tag> <nm_train.py args...>   (refuses to start if the 3080 has any compute process)
R=/media/daikso/Tony/CT-rate/owl18/nod_mil5; PY=$HOME/miniconda3/envs/radar/bin/python; TAG=$1; shift
n=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -c .)
if [ "$n" != "0" ]; then echo "$TAG refused: 3080 busy ($n compute procs) $(date '+%F %T')" >> $R/logs/train_done.txt; exit 1; fi
T0=$(date +%s)
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader -l 5 > $R/logs/gpu_$TAG.csv 2>/dev/null &
LP=$!
nice -n 10 $PY -B $R/src/${NM_SCRIPT:-nm_train.py} --cfg $TAG "$@" > $R/logs/train_$TAG.log 2>&1 &
TP=$!
wait $TP; RC=$?
kill $LP 2>/dev/null
UT=$(awk -F', ' '{gsub(/ %/,"",$2); s+=$2; n++} END {if(n) printf "%.1f%% (n=%d)", s/n, n}' $R/logs/gpu_$TAG.csv)
echo "$TAG rc=$RC sec=$(( $(date +%s) - T0 )) gpu_util_mean=$UT end=$(date '+%F %T')" >> $R/logs/train_done.txt
