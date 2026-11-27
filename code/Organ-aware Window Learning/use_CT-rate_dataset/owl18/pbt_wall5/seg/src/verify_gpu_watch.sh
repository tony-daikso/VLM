#!/bin/bash
# runs pbt5_verify_gpu.py once the 3080 phase-A verification extraction has finished (logs/DONE_v3080.json)
cd /media/daikso/Tony/CT-rate/owl18/pbt_wall5/seg
source ~/miniconda3/etc/profile.d/conda.sh && conda activate radar
until [ -f logs/DONE_v3080.json ] || [ -f STOP ]; do sleep 60; done
nice -n 10 python src/pbt5_verify_gpu.py --ids-file lists/verify_all.txt --masks masks_verify --emb emb_verify --out verify_gpu_3080.csv > logs/verify_gpu_3080.log 2>&1
