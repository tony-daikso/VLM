#!/bin/bash
# Spark: full 5-fold CV (all train, both hosts) + final (all train, E* = median best epoch) + dev predicted once.
# Config = pilot config; only --draws scaled with cohort size (6000 x 21.5k/11.8k ~= 11000) so passes over positives stay equal.
# Starts only when every cohort row has a patch file and no other f_train.py runs (GPU = 1 job at a time).
cd ~/Desktop/Tony/mosaic_5mm/F_MIL
PY=~/Desktop/Tony/radar_env/bin/python
while pgrep -f "src/f_train.py" > /dev/null; do sleep 60; done
while [ ! -f work/SYNC_DONE ]; do sleep 60; done
OMP_NUM_THREADS=4 nice -n 5 $PY -W ignore src/f_train.py --mode cv --cfg full --hosts spark,ct --draws 11000 > logs/train_full_cv.out 2>&1 || { echo "cv exit $?" >> logs/train_full_cv.out; exit 1; }
OMP_NUM_THREADS=4 nice -n 5 $PY -W ignore src/f_train.py --mode final --cfg full --hosts spark,ct --draws 11000 > logs/train_full_final.out 2>&1
echo "final exit $?" >> logs/train_full_final.out
