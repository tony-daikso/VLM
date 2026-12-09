#!/bin/bash
#SBATCH --job-name=fm_eval_masks
#SBATCH --partition=p01
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=00:40:00
#SBATCH --output=/mnt/shared/p01/Tony/foundation_model/_runs/eval_amos_seg/slurm_%x_%j.log
# AMOS22 標註 -> 與快取同格點的 .fmc（CPU 作業，不佔 GPU）。提交：mkdir -p <_runs/eval_amos_seg>; sbatch slurm/eval_masks.sbatch
BASE=/mnt/shared/p01/Tony/foundation_model
cd $BASE
export PYTHONPATH=$BASE:$BASE/_pylib OMP_NUM_THREADS=1
/mnt/shared/p01/Tony/envs/ctft/bin/python scripts/eval_build_amos_masks.py --out-dir $BASE/_runs/eval_amos_seg/masks --workers 8
