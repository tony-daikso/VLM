#!/bin/bash
# usage: j1_i1b_run.sh fit|eval   (CT-rate CPU only, nice 10, OMP 2) -- J1 copy of I1b run.sh; no final stage.
cd /media/daikso/Tony/CT-rate/owl18/mosaic_5mm/J1_seeds/i1b_ens6
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=""
mkdir -p logs work tables
for s in $*; do
  nice -n 10 /home/daikso/miniconda3/envs/radar/bin/python -B -W ignore ../src/j1_i1b_stack.py $s > logs/$s.log 2>&1
  rc=$?; echo "rc=$rc" >> logs/$s.log; [ $rc -ne 0 ] && exit $rc
done
