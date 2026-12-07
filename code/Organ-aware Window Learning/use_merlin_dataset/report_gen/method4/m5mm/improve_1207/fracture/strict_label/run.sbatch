#!/bin/bash
#SBATCH -J m5_split
#SBATCH -p p01
#SBATCH -x cnode2-001
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -o /mnt/home/tony.tu/Tony/merlin_m4/fracture_improve/strict_label/slurm_%j.out
set -uo pipefail
export M5=/mnt/home/tony.tu/Tony/merlin_m4
source $M5/env/m5/bin/activate
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTHONUNBUFFERED=1
python $M5/fracture_improve/strict_label/ev.py
