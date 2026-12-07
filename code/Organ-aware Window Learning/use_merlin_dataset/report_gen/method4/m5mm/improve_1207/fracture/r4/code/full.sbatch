#!/bin/bash
#SBATCH -J r4_full
#SBATCH -p p01
#SBATCH --gres=gpu:h100:1
#SBATCH -x cnode2-001
#SBATCH -c 12
#SBATCH --mem=96G
#SBATCH --array=0-7
#SBATCH -o /mnt/home/tony.tu/Tony/merlin_m4/fracture_improve/r4/logs/full_%A_%a.out
M5=/mnt/home/tony.tu/Tony/merlin_m4; R=$M5/fracture_improve/r4
source $M5/env/m5_activate.sh
python $R/code/radar5_extract.py --ids $M5/lists/ids_trval.txt --out $R/full/s$SLURM_ARRAY_TASK_ID --shard $SLURM_ARRAY_TASK_ID/8 --workers 3
