#!/bin/bash
# Spark driver: wait for CT-rate crop -> pull CT crops -> merge -> 5-fold seed 0 then seed 2 on GB10.
set -u
C=~/Desktop/Tony/hiatal_hernia_5mm/C_cnn; P=~/Desktop/Tony/radar_env/bin/python; CT=daikso@192.168.0.189:/media/daikso/Tony/CT-rate/owl18/hiatal_hernia_5mm/C_cnn
cd $C
say() { echo "[$(date '+%F %T')] $*"; }
until ssh daikso@192.168.0.189 "test -f /media/daikso/Tony/CT-rate/owl18/hiatal_hernia_5mm/C_cnn/work/crop_ct/DONE_crop_ct"; do sleep 120; done
say "CT crop done; pulling"
mkdir -p work/crop_ct
rsync -a $CT/work/crop_ct/ work/crop_ct/ || { say "rsync failed"; exit 1; }
say "merge"
OMP_NUM_THREADS=2 nice -n 10 $P src/c_merge.py --work work --parts "work/crop_spark|spark" "work/crop_ct|ct" --split work/split_traindev.csv \
  --labels work/labels_disease18.csv --oldmaster work/size_type_text.csv || { say "merge failed"; exit 1; }
for s in 0 2; do
  say "train seed $s"
  $P src/c_cnn.py --root $C --folds 0,1,2,3,4 --epochs 12 --seed $s > logs/train_s$s.log 2>&1 || say "train seed $s failed"
  ssh daikso@192.168.0.189 "mkdir -p /media/daikso/Tony/CT-rate/owl18/hiatal_hernia_5mm/C_cnn/work/cnn"; rsync -a work/cnn/s$s $CT/work/cnn/ && say "pushed s$s"
done
say "all done"; touch logs/DRIVE_SPARK_DONE
