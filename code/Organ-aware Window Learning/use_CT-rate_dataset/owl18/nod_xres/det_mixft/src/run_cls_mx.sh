#!/bin/bash
# det_mixft: cells 5, 6 in parallel on CT-rate CPU (same env as det_infer/src/run_cls_all.sh), then the table + paired deltas.
cd /media/daikso/Tony/CT-rate/owl18/nod_xres/det_mixft
P=/home/daikso/miniconda3/envs/radar/bin/python
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
T=$(date +%m%d_%H%M)
PIDS=""
for c in 5 6; do nice -n 5 $P -B src/mx_cls.py --cells $c > logs/cls_cell${c}_$T.log 2>&1 & PIDS="$PIDS $!"; done
RC=0; for p in $PIDS; do wait $p || RC=1; done
echo "cells rc $RC $(date '+%F %T')" | tee logs/cls_mx_$T.status
$P -B src/mx_eval.py > logs/eval_mx_$T.log 2>&1; echo "eval rc $? $(date '+%F %T')" | tee -a logs/cls_mx_$T.status
echo ALLDONE | tee -a logs/cls_mx_$T.status
