#!/bin/bash
#SBATCH -J sl_exp
#SBATCH -p p01
#SBATCH -x cnode2-001
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -o /mnt/home/tony.tu/Tony/merlin_m4/sludge_improve/head/logs/%x_%j.out
source /mnt/home/tony.tu/Tony/merlin_m4/env/m5/bin/activate
export OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1
python /mnt/home/tony.tu/Tony/merlin_m4/sludge_improve/head/exp.py $STAGE $FINAL
