#!/bin/bash
# usage: f_run.sh <cfg> <hosts> [extra f_train args]   (Spark GB10; cv then nothing else; final is run separately)
cd ~/Desktop/Tony/mosaic_5mm/F_MIL
CFG=$1; HOSTS=$2; shift 2
PY=~/Desktop/Tony/radar_env/bin/python
OMP_NUM_THREADS=4 nice -n 5 $PY -W ignore src/f_train.py --mode cv --cfg $CFG --hosts $HOSTS "$@" > logs/train_${CFG}_cv.out 2>&1
echo "exit $?" >> logs/train_${CFG}_cv.out
