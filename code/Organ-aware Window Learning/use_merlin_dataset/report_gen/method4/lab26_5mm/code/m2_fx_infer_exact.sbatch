#!/bin/bash
#SBATCH -p p01
#SBATCH --exclude=cnode2-001,cnode2-016
#SBATCH -c 8
#SBATCH --mem=60G
#SBATCH -t 60
#SBATCH -J m2fxinfE
#SBATCH -o /mnt/home/tony.tu/Tony/merlin_m4/lab26_5mm/logs/m2fxinfE_%A_%a.out
source /mnt/home/tony.tu/Tony/merlin_m4/env/m5_activate.sh
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
D=(lab26_5mm lab26_thin_best); d=/mnt/home/tony.tu/Tony/merlin_m4/${D[$SLURM_ARRAY_TASK_ID]}
/usr/bin/time -v python $d/code/m2_fx_infer.py --model-dir $d/models_m2/fracture_exact --split val --compare $d/cand/fracture_ycs_allscores.npz 2>&1 | grep -vE "^\s+(Page|Volun|Invol|Swaps|File sys|Socket|Signals|Average|Exit|Minor|Major)"
