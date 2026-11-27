#!/bin/bash
# U6 middle stacks driver (CT-rate CPU).  usage:  bash run_u6.sh 5mm   |   bash run_u6.sh orig   (validation gate)
#   5mm : out5mm/{nodule3_emb/runs/lin_r_*, R4, R2, R3}; dev = predictions only (R3 stage predict)
#   orig: out_repro/... ; R3 stage final (reproduces the original one dev evaluation)
# Optional env: SKIP_EMB=1 (reuse existing emb runs), FIB_ONLY=1 / NOD_ONLY=1, NJ (joblib jobs, default 3).
set -euo pipefail
P=${1:?preset orig|5mm}
U=/media/daikso/Tony/CT-rate/owl18/all5mm/heads/U6_stacks
PY=~/miniconda3/envs/radar/bin/python
NJ=${NJ:-3}
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
cd $U/src
OUT=$([ "$P" = 5mm ] && echo $U/out5mm || echo $U/out_repro)
mkdir -p $OUT $U/logs
L=$U/logs/${P}_$(date +%m%d_%H%M)
say() { echo "[$(date +%F' '%T)] $*" | tee -a $L.driver.log; }
if [ "${FIB_ONLY:-0}" != 1 ]; then
  if [ "${SKIP_EMB:-0}" != 1 ]; then
    say "n3_emb lin_r"; nice -n 10 $PY u6_n3_emb.py --preset $P --runs lin_r --device cpu --threads 4 > $L.emb.log 2>&1
  fi
  say "R4"; nice -n 10 $PY u6_n3_stack.py --preset $P --emb-runs $OUT/nodule3_emb/runs --sets R4 --n-jobs $NJ > $L.R4.log 2>&1
fi
if [ "${NOD_ONLY:-0}" != 1 ]; then
  say "R2"; nice -n 10 $PY u6_fib_r2.py --preset $P --n-jobs $NJ > $L.R2.log 2>&1
  say "R3 oof"; nice -n 10 $PY u6_fib3.py oof --preset $P --r2-dir $OUT/R2 > $L.R3oof.log 2>&1
  if [ "$P" = 5mm ]; then
    say "R3 predict"; nice -n 10 $PY u6_fib3.py predict --preset $P --r2-dir $OUT/R2 > $L.R3pred.log 2>&1
  else
    say "R3 final"; nice -n 10 $PY u6_fib3.py final --preset $P --r2-dir $OUT/R2 > $L.R3final.log 2>&1
  fi
fi
say "DONE $P -> $OUT"
