#!/bin/bash
# usage: fb_run.sh <mode> <cfg> [extra fb_train args]   (Spark GB10, one fb_train job at a time; vLLM of root never touched)
B=~/Desktop/Tony/fibrosis_balmil5; PY=~/Desktop/Tony/radar_env/bin/python
cd $B; MODE=$1; CFG=$2; shift 2
echo "$(date '+%F %T') queued $MODE $CFG $*" >> logs/queue.log
while pgrep -f "src/fb_train.py" > /dev/null || pgrep -f "src/f_train.py|src/i2_train.py" > /dev/null; do sleep 60; done
echo "$(date '+%F %T') start $MODE $CFG" >> logs/queue.log
T0=$(date +%s)
OMP_NUM_THREADS=4 nice -n 5 $PY -W ignore src/fb_train.py --mode $MODE --cfg $CFG "$@" > logs/train_${CFG}_${MODE}.out 2>&1
RC=$?
echo "$(date '+%F %T') end $MODE $CFG rc=$RC sec=$(( $(date +%s) - T0 ))" >> logs/queue.log
exit $RC
