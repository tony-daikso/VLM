#!/bin/bash
#SBATCH -p p01
#SBATCH --exclude=cnode2-001,cnode2-016
#SBATCH -c 16
#SBATCH --mem=90G
#SBATCH -t 60
#SBATCH -J m2pure
#SBATCH -o /mnt/home/tony.tu/Tony/merlin_m4/lab26_5mm/logs/m2pure_%j.out
source /mnt/home/tony.tu/Tony/merlin_m4/env/m5_activate.sh
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=16
cd /mnt/home/tony.tu/Tony/merlin_m4/lab26_5mm
echo "node=$(hostname) start=$(date +%s)"
python code/m2_pure_edema.py; rc=$?
echo "RC=$rc end=$(date +%s)"; exit $rc
