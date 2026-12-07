#!/bin/bash
#SBATCH -J fx_head
#SBATCH -p p01
#SBATCH -x cnode2-001
#SBATCH -c 16
#SBATCH --mem=120G
#SBATCH -o /mnt/home/tony.tu/Tony/merlin_m4/fracture_improve/head/logs/head_%j.out
source /mnt/home/tony.tu/Tony/merlin_m4/env/m5/bin/activate
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONUNBUFFERED=1
python /mnt/home/tony.tu/Tony/merlin_m4/fracture_improve/head/exp_cpu.py $@
