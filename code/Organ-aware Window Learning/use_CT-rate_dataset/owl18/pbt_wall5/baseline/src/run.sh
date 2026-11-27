#!/bin/bash
# usage: run.sh <script.py> <logname> [args...]   (CPU only, nice 10, 2 threads)
cd /media/daikso/Tony/CT-rate/owl18/pbt_wall5/baseline
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=
s=$1; l=$2; shift 2
nice -n 10 /home/daikso/miniconda3/envs/radar/bin/python -W ignore src/$s "$@" > logs/$l.log 2>&1
echo "exit $?" >> logs/$l.log
