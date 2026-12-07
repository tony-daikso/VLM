#!/bin/bash
#SBATCH -J sl_hu
#SBATCH -p p01
#SBATCH -x cnode2-001
#SBATCH -c 2
#SBATCH --mem=8G
#SBATCH -o /mnt/home/tony.tu/Tony/merlin_m4/sludge_improve/head/logs/%x_%A_%a.out
source /mnt/home/tony.tu/Tony/merlin_m4/env/m5/bin/activate
python /mnt/home/tony.tu/Tony/merlin_m4/sludge_improve/head/gb_hu.py $SLURM_ARRAY_TASK_ID 40 /mnt/home/tony.tu/Tony/merlin_m4/sludge_improve/head
