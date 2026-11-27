#!/bin/bash
# all5mm: SAME-HARDWARE THIN baseline of the middle stacks (R4, R2, R3) with U6's code, inputs = the Spark/CT-rate re-runs of
# the thin bases (U3 out_thin, U4 repro/v6, U5 runs_thin, U6 CPU lin_r rebuild).  Same procedure as the 5 mm run
# (R3: arm A only, oof + predict; dev = predictions only).  Output: heads/U6_stacks/out_thinhw/.
set -euo pipefail
H=/media/daikso/Tony/CT-rate/owl18/all5mm/heads
U=$H/U6_stacks
PY=~/miniconda3/envs/radar/bin/python
BK=/media/daikso/Tony/A6000/Tony_backup_20261116/Tony/VLM/ctrate_owl18
OUT=$U/out_thinhw
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
OV="--preset orig --radar-root $H/U3_radar_base/out_thin --owl-root $H/U4_owl_probe/repro/v6/runs --opt6-runs $H/U5_opt6/runs_thin \
    --emb-runs $U/out_repro/nodule3_emb/runs --radar-h5 $BK/data/ctrate_radar.h5 --out $OUT"
mkdir -p $OUT /media/daikso/Tony/CT-rate/owl18/all5mm/logs
L=/media/daikso/Tony/CT-rate/owl18/all5mm/logs/thinhw_$(date +%m%d_%H%M)
cd $U/src
echo "R4 $(date)"; nice -n 10 $PY u6_n3_stack.py $OV --sets R4 --n-jobs 3 > $L.R4.log 2>&1
echo "R2 $(date)"; nice -n 10 $PY u6_fib_r2.py $OV --n-jobs 3 > $L.R2.log 2>&1
echo "R3 oof $(date)"; nice -n 10 $PY u6_fib3.py oof $OV --arms A --r2-dir $OUT/R2 > $L.R3oof.log 2>&1
echo "R3 predict $(date)"; nice -n 10 $PY u6_fib3.py predict $OV --arms A --r2-dir $OUT/R2 > $L.R3pred.log 2>&1
echo "THINHW_DONE $(date)"; ls $OUT $OUT/*
