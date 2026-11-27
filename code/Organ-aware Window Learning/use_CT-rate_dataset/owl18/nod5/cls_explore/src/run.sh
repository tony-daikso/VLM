#!/bin/bash
# usage: bash run.sh <stage> [threads]   (CPU only, nice 10)
ST=$1; TH=${2:-8}
cd /media/daikso/Tony/CT-rate/owl18/nod5/cls_explore/src
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=$TH MKL_NUM_THREADS=$TH OPENBLAS_NUM_THREADS=$TH
nice -n 10 /home/daikso/miniconda3/envs/radar/bin/python ce.py $ST > ../logs/${ST}_$(date +%m%d_%H%M).log 2>&1
