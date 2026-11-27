#!/bin/bash
# pbt_wall5 seg: CPU stage builder (5 mm-sim from crop_int16), nice 10 / ionice idle-ish. STOP: touch seg/STOP (drains, exits).
# usage: bash src/run_prep.sh [workers]
A=/media/daikso/Tony/CT-rate/owl18/pbt_wall5/seg
cd $A || exit 1
source ~/miniconda3/etc/profile.d/conda.sh && conda activate radar
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
echo $$ > logs/run_prep.pid
nice -n 10 python src/pbt5_prep.py --ids-file lists/todo_5mm.txt --workers ${1:-6} >> logs/prep.log 2>&1
echo "$(date '+%F %T') run_prep rc=$?" >> logs/prep.log
