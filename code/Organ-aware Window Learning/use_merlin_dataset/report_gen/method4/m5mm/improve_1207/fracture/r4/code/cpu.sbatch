#!/bin/bash
#SBATCH -J r4_cpu
#SBATCH -p p01
#SBATCH -x cnode2-001
#SBATCH -c 16
#SBATCH --mem=128G
#SBATCH -o /mnt/home/tony.tu/Tony/merlin_m4/fracture_improve/r4/logs/cpu_%j.out
M5=/mnt/home/tony.tu/Tony/merlin_m4
source $M5/env/m5_activate.sh
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
python $M5/fracture_improve/r4/code/r4_cpu.py 8
