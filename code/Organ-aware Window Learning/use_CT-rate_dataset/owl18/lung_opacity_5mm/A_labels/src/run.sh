#!/bin/bash
# usage: run.sh <script.py> <logname>   (CPU only, nice 10, 2 threads)
cd /media/daikso/Tony/CT-rate/owl18/lung_opacity_5mm/A_labels
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=""
nice -n 10 /home/daikso/miniconda3/envs/radar/bin/python -W ignore src/$1 > logs/$2.log 2>&1
echo "exit $?" >> logs/$2.log
