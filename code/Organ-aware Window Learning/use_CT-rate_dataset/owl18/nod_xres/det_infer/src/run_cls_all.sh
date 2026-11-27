#!/bin/bash
# nod_xres det_infer: thin cells 1, 3 in parallel on CT-rate CPU (3080 reserved for the probe agent); 5 mm refit cells 2, 4 only if
# their OOF file is missing (they were started separately 11-26 17:28); then the combined table + paired deltas.
cd /media/daikso/Tony/CT-rate/owl18/nod_xres/det_infer
P=/home/daikso/miniconda3/envs/radar/bin/python
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
T=$(date +%m%d_%H%M)
PIDS=""
for c in 1 3; do nice -n 5 $P -B src/xres_det_cls.py --cells $c > logs/cls_cell${c}_$T.log 2>&1 & PIDS="$PIDS $!"; done
for c in 2 4; do [ -f results/oof_cell${c}_refit5.npz ] || { nice -n 5 $P -B src/xres_det_cls.py --cells $c --refit5 > logs/cls_cell${c}_refit5_$T.log 2>&1 & PIDS="$PIDS $!"; }; done
RC=0; for p in $PIDS; do wait $p || RC=1; done
echo "cells rc $RC $(date '+%F %T')" | tee logs/cls_all_$T.status
for c in 1 2 3 4; do f=results/oof_cell$c.npz; [ $c = 2 -o $c = 4 ] && f=results/oof_cell${c}_refit5.npz; [ -f $f ] || { echo "missing $f" | tee -a logs/cls_all_$T.status; exit 1; }; done
$P -B src/xres_eval.py > logs/eval_$T.log 2>&1; echo "eval rc $? $(date '+%F %T')" | tee -a logs/cls_all_$T.status
$P -B src/xres_eval.py --no-refit5 > logs/eval_nod5bases_$T.log 2>&1; echo "eval_nod5bases rc $? $(date '+%F %T')" | tee -a logs/cls_all_$T.status
echo ALLDONE | tee -a logs/cls_all_$T.status
