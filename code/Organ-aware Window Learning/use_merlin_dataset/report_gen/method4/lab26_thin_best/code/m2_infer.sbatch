#!/bin/bash
#SBATCH -p p01
#SBATCH --exclude=cnode2-001,cnode2-016
#SBATCH -c 16
#SBATCH --mem=120G
#SBATCH -t 120
#SBATCH -J m2_infer
#SBATCH -o /mnt/home/tony.tu/Tony/merlin_m4/lab26_thin_best/logs/m2infer_%j.out
source /mnt/home/tony.tu/Tony/merlin_m4/env/m5_activate.sh
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=16
echo "start=$(date +%s)"
python /mnt/home/tony.tu/Tony/merlin_m4/lab26_thin_best/code/m2_infer.py --verify "$@"
echo "RC=$? end=$(date +%s)"
