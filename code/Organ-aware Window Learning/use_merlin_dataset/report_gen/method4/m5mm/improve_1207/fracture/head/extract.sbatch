#!/bin/bash
#SBATCH -J fx_ext
#SBATCH -p p01
#SBATCH -x cnode2-001
#SBATCH -c 2
#SBATCH --mem=12G
#SBATCH --array=0-19
#SBATCH -o /mnt/home/tony.tu/Tony/merlin_m4/fracture_improve/head/logs/ext_%a.out
source $M5/env/m5/bin/activate 2>/dev/null || source /mnt/home/tony.tu/Tony/merlin_m4/env/m5/bin/activate
python /mnt/home/tony.tu/Tony/merlin_m4/fracture_improve/head/extract.py $SLURM_ARRAY_TASK_ID 20
