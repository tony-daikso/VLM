#!/bin/bash
set -e
cd /media/daikso/Tony/CT-rate/owl18/lung_opacity_5mm/B_fusion
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
P=/home/daikso/miniconda3/envs/radar/bin/python
nice -n 10 $P -u src/bf_band.py > logs/band.log 2>&1
nice -n 10 $P -u src/bf_fit.py > logs/fit.log 2>&1
