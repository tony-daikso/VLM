#!/bin/bash
# usage: e_run.sh <mode> <cfg> [extra e_train args]      (CT-rate RTX 3080, one job at a time)
# Queues politely: waits until the 3080 has NO compute process of anybody (never stops / shares with other sessions' jobs),
# and until the patch sync is complete.  GPU util is logged by e_train.py (logs/gpu_<cfg>_<mode>.csv).
B=/media/daikso/Tony/CT-rate/owl18/emphysema_balmil5; PY=/home/daikso/miniconda3/envs/radar/bin/python
cd $B; MODE=$1; CFG=$2; shift 2
echo "$(date '+%F %T') queued $MODE $CFG $*" >> logs/queue.log
while [ ! -f logs/patch_sync.done ]; do sleep 60; done
H=$(echo "$*" | sed -n 's/.*--hosts \([^ ]*\).*/\1/p'); H=${H:-spark,ct}
if [[ "$*" != *"--ram 0"* ]]; then while [ ! -f work/pack_${H//,/_}.u8 ]; do sleep 60; done; fi
while true; do
  n=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -c .)
  if [ "$n" = "0" ]; then sleep 20; n=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -c .); [ "$n" = "0" ] && break; fi
  sleep 60
done
echo "$(date '+%F %T') start $MODE $CFG" >> logs/queue.log
T0=$(date +%s)
OMP_NUM_THREADS=4 nice -n 5 $PY -W ignore src/e_train.py --mode $MODE --cfg $CFG "$@" > logs/train_${CFG}_${MODE}.out 2>&1
RC=$?
echo "$(date '+%F %T') end $MODE $CFG rc=$RC sec=$(( $(date +%s) - T0 ))" >> logs/queue.log
exit $RC
