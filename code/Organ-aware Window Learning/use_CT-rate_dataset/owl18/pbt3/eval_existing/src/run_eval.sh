#!/bin/bash
cd /media/daikso/Tony/CT-rate/owl18/pbt3/eval_existing
export PBT3_E=$PWD/$1 PBT3_NBOOT=$2 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=
mkdir -p $PBT3_E/logs
nice -n 10 /home/daikso/miniconda3/envs/radar/bin/python -W ignore src/pbt3_eval.py > $PBT3_E/logs/eval.log 2>&1; echo "exit $?" >> $PBT3_E/logs/eval.log
nice -n 10 /home/daikso/miniconda3/envs/radar/bin/python -W ignore src/pbt3_figs.py > $PBT3_E/logs/figs.log 2>&1; echo "exit $?" >> $PBT3_E/logs/figs.log
