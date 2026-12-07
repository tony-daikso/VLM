#!/bin/bash
#SBATCH -J fx_mil
#SBATCH -p p01
#SBATCH -x cnode2-001
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=100G
#SBATCH -o /mnt/home/tony.tu/Tony/merlin_m4/fracture_improve/head/logs/mil_%j.out
source /mnt/home/tony.tu/Tony/merlin_m4/env/m5/bin/activate
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
( while true; do nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader >> /mnt/home/tony.tu/Tony/merlin_m4/fracture_improve/head/logs/gpuutil_$SLURM_JOB_ID.log; sleep 5; done ) &
python /mnt/home/tony.tu/Tony/merlin_m4/fracture_improve/head/mil.py $@
