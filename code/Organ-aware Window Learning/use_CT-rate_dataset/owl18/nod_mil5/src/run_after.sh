#!/bin/bash
# usage: run_after.sh <tag> <nm_train2 args...> : waits until the 3080 has no compute process for 3 consecutive minutes
# (ours or anyone's), then runs run_train.sh with nm_train2.py.  STOP file: logs/STOP_QUEUE
R=/media/daikso/Tony/CT-rate/owl18/nod_mil5
free=0
while [ $free -lt 6 ]; do
  [ -e $R/logs/STOP_QUEUE ] && exit 0
  n=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -c .)
  if [ "$n" = "0" ]; then free=$((free+1)); else free=0; fi
  sleep 30
done
NM_SCRIPT=nm_train2.py $R/src/run_train.sh "$@"
