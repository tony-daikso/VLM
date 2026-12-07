#!/bin/bash
#SBATCH -p p01 -x cnode2-001 --gres=gpu:1 -c 16 --mem=64G
source /mnt/home/tony.tu/Tony/merlin_m4/env/m5/bin/activate
cd /mnt/home/tony.tu/Tony/merlin_m4/fracture_improve/ts_ft
( while true; do echo "$(date +%T),$(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader)" >> runs/util_$SLURM_JOB_ID.log; sleep 5; done ) &
python tsft_train.py "$@"
