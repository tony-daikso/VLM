#!/bin/bash
# usage: run.sh fit|eval|final   (CT-rate CPU only, nice 10, OMP 2)
cd /media/daikso/Tony/CT-rate/owl18/mosaic_5mm/I1_final_stack
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=""
nice -n 10 /home/daikso/miniconda3/envs/radar/bin/python -B -W ignore src/i1_stack.py "$@" > logs/$1.log 2>&1
echo "rc=$?" >> logs/$1.log
