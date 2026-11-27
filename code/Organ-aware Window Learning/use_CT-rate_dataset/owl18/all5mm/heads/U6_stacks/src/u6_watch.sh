#!/bin/bash
# U6 5 mm watcher (CT-rate): every 20 min checks the U3/U4/U5 out5mm outputs + the 5 mm RADAR h5 (u6_ready.py, files
# unchanged >= 10 min) and runs each U6 stage as soon as its inputs are complete:
#   emb  (h5)                          -> out5mm/nodule3_emb/runs/lin_r_{cum,soft}   (~80 min CPU under load)
#   R4   (emb + U3 radar5 + U5 nod_rflat x9)        -> out5mm/R4
#   fib  (U3 radar5 + U4 owl3 + U5 3 fib extras)    -> out5mm/R2, out5mm/R3 (oof + predict; no dev metric)
# Writes out5mm/U6_DONE.json when all three are done, then exits. Gives up after 40 h. Stop: kill $(cat logs/u6_watch.pid)
U=/media/daikso/Tony/CT-rate/owl18/all5mm/heads/U6_stacks
PY=~/miniconda3/envs/radar/bin/python
OUT=$U/out5mm
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
cd $U/src
echo $$ > $U/logs/u6_watch.pid
W=$U/logs/u6_watch.log
say() { echo "[$(date +%F' '%T)] $*" >> $W; }
T0=$(date +%s)
say "watcher start pid $$"
while true; do
  st=$($PY u6_ready.py --preset 5mm 2>&1 | tail -1)
  say "ready: $st"
  if echo "$st" | grep -q '"emb": true' && [ ! -f $OUT/nodule3_emb/runs/lin_r_soft/meta.json ]; then
    say "run emb"; nice -n 10 $PY u6_n3_emb.py --preset 5mm --runs lin_r --device cpu --threads 4 > $U/logs/5mm_emb.log 2>&1 || say "emb FAILED"
  fi
  if echo "$st" | grep -q '"R4": true' && [ -f $OUT/nodule3_emb/runs/lin_r_soft/meta.json ] && [ ! -f $OUT/R4/meta.json ]; then
    say "run R4"; nice -n 10 $PY u6_n3_stack.py --preset 5mm --sets R4 --n-jobs 3 > $U/logs/5mm_R4.log 2>&1 || say "R4 FAILED"
  fi
  if echo "$st" | grep -q '"fib": true' && [ ! -f $OUT/R3/models.pkl ]; then
    say "run R2"; nice -n 10 $PY u6_fib_r2.py --preset 5mm --n-jobs 3 > $U/logs/5mm_R2.log 2>&1 || say "R2 FAILED"
    say "run R3 oof"; nice -n 10 $PY u6_fib3.py oof --preset 5mm --r2-dir $OUT/R2 > $U/logs/5mm_R3oof.log 2>&1 || say "R3 oof FAILED"
    say "run R3 predict"; nice -n 10 $PY u6_fib3.py predict --preset 5mm --r2-dir $OUT/R2 > $U/logs/5mm_R3pred.log 2>&1 || say "R3 predict FAILED"
  fi
  if [ -f $OUT/R4/meta.json ] && [ -f $OUT/R2/meta.json ] && [ -f $OUT/R3/models.pkl ]; then
    $PY u6_summary.py --out $OUT > $OUT/U6_DONE.json 2>> $W && say "ALL DONE -> $OUT/U6_DONE.json"; exit 0
  fi
  if grep -q FAILED $W; then say "stopping: a stage failed (see logs)"; exit 1; fi
  [ $(( $(date +%s) - T0 )) -gt 144000 ] && { say "timeout 40 h"; exit 2; }
  sleep 1200
done
