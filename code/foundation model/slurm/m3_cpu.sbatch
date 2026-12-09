#!/bin/bash
#SBATCH --job-name=fm_m3_cpu
#SBATCH --partition=p01
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=00:40:00
#SBATCH --output=/mnt/shared/p01/Tony/foundation_model/_runs/m3_seg/slurm_%x_%j.log
# M3 CPU 作業：CMD 環境變數為要執行的指令（python 為 ctft 環境）
BASE=/mnt/shared/p01/Tony/foundation_model
cd $BASE
export PYTHONPATH=$BASE:$BASE/_pylib OMP_NUM_THREADS=1 FM_BLOSC_THREADS=1
PY=/mnt/shared/p01/Tony/envs/ctft/bin/python
eval "$CMD"
