#!/bin/bash
#SBATCH -J d5_test
#SBATCH -A MST113181
#SBATCH -p dev
#SBATCH --gres=gpu:1
#SBATCH -c 12
#SBATCH -t 00:20:00
#SBATCH -o /work/james128333/Tony/det5mm/logs/slurm_%j.out
source /work/james128333/Tony/det5mm/src/env.sh
nvidia-smi --query-gpu=name,memory.total --format=csv
head -5 $D/lists/batch1_5k_ids.txt > $D/lists/test5_ids.txt
date
$PY $D/src/s1_thin.py --ids-file $D/lists/test5_ids.txt --out labels15 --tag thin_test --workers 5 --post-workers 2
date
ls -la $D/labels15
echo ALLDONE
