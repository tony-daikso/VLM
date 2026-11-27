#!/bin/bash
# usage: run.sh fit|eval|final|all   (CT-rate CPU only, nice 10, OMP 2)
cd /media/daikso/Tony/CT-rate/owl18/mosaic_5mm/I1b_final_stack_ens3
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=""
stages="$1"; [ "$1" = all ] && stages="fit eval final"
for s in $stages; do
  nice -n 10 /home/daikso/miniconda3/envs/radar/bin/python -B -W ignore src/i1b_stack.py $s > logs/$s.log 2>&1
  rc=$?; echo "rc=$rc" >> logs/$s.log; [ $rc -ne 0 ] && exit $rc
done
