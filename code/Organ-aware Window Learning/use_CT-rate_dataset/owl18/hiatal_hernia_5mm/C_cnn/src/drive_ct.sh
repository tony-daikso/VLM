#!/bin/bash
# CT-rate driver: wait for own crop + Spark crop transfer -> merge -> 5-fold seed 1 on RTX 3080.
set -u
C=/media/daikso/Tony/CT-rate/owl18/hiatal_hernia_5mm/C_cnn
source ~/miniconda3/etc/profile.d/conda.sh; conda activate radar; P=python
A=/media/daikso/Tony/CT-rate/owl18/all5mm
cd $C
say() { echo "[$(date '+%F %T')] $*"; }
until [ -f work/crop_ct/DONE_crop_ct ] && [ -f work/crop_spark/DONE_crop_spark ]; do sleep 120; done
sleep 60   # let the Spark rsync finish its last file
say "merge"
OMP_NUM_THREADS=2 nice -n 10 $P src/c_merge.py --work work --parts "work/crop_spark|spark" "work/crop_ct|ct" --split $A/lists/split_traindev.csv \
  --labels /media/daikso/Tony/CT-rate/owl18/labels_disease18.csv --oldmaster work/size_type_text.csv || { say "merge failed"; exit 1; }
say "train seed 1"
$P src/c_cnn.py --root $C --folds 0,1,2,3,4 --epochs 12 --seed 1 > logs/train_s1.log 2>&1 || say "train seed 1 failed"
say "all done"; touch logs/DRIVE_CT_DONE
