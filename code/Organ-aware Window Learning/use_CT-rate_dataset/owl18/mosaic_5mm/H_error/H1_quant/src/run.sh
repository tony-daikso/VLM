#!/bin/bash
# usage: run.sh <script.py> <logname>   (CT-rate CPU only, nice 10, OMP 2)
cd /media/daikso/Tony/CT-rate/owl18/mosaic_5mm/H_error/H1_quant
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
nice -n 10 /home/daikso/miniconda3/envs/radar/bin/python -W ignore src/$1 > logs/$2.log 2>&1
echo "exit $?" >> logs/$2.log
