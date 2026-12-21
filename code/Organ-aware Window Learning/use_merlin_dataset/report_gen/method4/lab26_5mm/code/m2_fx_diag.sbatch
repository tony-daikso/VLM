#!/bin/bash
#SBATCH -p p01
#SBATCH --exclude=cnode2-001,cnode2-016
#SBATCH -c 16
#SBATCH --mem=60G
#SBATCH -t 60
#SBATCH -J m2fxdiag
#SBATCH -o /mnt/home/tony.tu/Tony/merlin_m4/lab26_5mm/logs/m2fxdiag_%A_%a.out
source /mnt/home/tony.tu/Tony/merlin_m4/env/m5_activate.sh
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
S=(5mm thin); for t in 3 16 2; do OMP_NUM_THREADS=$t OPENBLAS_NUM_THREADS=$t python /mnt/home/tony.tu/Tony/merlin_m4/lab26_5mm/code/m2_fx_diag_omp.py ${S[$SLURM_ARRAY_TASK_ID]}; done
