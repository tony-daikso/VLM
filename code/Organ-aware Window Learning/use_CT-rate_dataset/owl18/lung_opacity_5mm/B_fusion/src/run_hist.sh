#!/bin/bash
cd /media/daikso/Tony/CT-rate/owl18/lung_opacity_5mm/B_fusion
until [ -f work/master.pkl ]; do sleep 20; done
sleep 30
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
ionice -c3 nice -n 15 /home/daikso/miniconda3/envs/radar/bin/python -u src/bf_hist.py > logs/hist.log 2>&1
