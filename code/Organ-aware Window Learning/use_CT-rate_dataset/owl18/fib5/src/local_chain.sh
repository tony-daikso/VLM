#!/bin/bash
# LOCAL fallback on the CT-rate RTX 3080 (free GPU only): waits until the 3080 has had NO compute process for 10 consecutive
# minutes, then runs CV (5 folds) -> final -> eval oof -> eval dev (once), cfg full_c1_5mm_local.
# Cancel any time (e.g. when the nano5b job is submitted instead):  touch /media/daikso/Tony/CT-rate/owl18/fib5/logs/STOP_LOCAL
R=/media/daikso/Tony/CT-rate/owl18/fib5; PY=$HOME/miniconda3/envs/radar/bin/python; CFG=full_c1_5mm_local
L=$R/logs/local_chain.log
say() { echo "[$(date '+%F %T')] $*" >> $L; }
stop() { [ -e $R/logs/STOP_LOCAL ] && { say "STOP_LOCAL found, exiting"; exit 0; }; }
say "waiting for a free 3080"
free=0
while [ $free -lt 10 ]; do
  stop
  n=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -c .)
  if [ "$n" = "0" ]; then free=$((free+1)); else free=0; fi
  sleep 60
done
say "3080 free for 10 min -> start CV"
stop; $R/src/run_train.sh $R $PY local_cv --mode cv --cfg $CFG --io_threads 12 --ahead 32
stop; [ -e $R/runs/$CFG/cv.done ] || { say "CV did not complete"; exit 1; }
say "CV done -> final"
$R/src/run_train.sh $R $PY local_final --mode final --cfg $CFG --io_threads 12 --ahead 32
[ -e $R/runs/$CFG/final.done ] || { say "final did not complete"; exit 1; }
cd $R && $PY src/fib5_eval.py oof $CFG > logs/eval_oof_$CFG.log 2>&1 && $PY src/fib5_eval.py dev $CFG > logs/eval_dev_$CFG.log 2>&1
say "LOCAL_CHAIN_DONE rc=$?"
