#!/bin/bash
# C 組流程串接（CPU only，nice 10，OMP 2）。等 c_build / c_build_x 結束後依序跑。
cd /media/daikso/Tony/CT-rate/owl18/mosaic_5mm/C_existing_feats
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
PY="nice -n 10 /home/daikso/miniconda3/envs/radar/bin/python -W ignore"
while pgrep -f "src/c_build.py" > /dev/null; do sleep 20; done
grep -q DONE logs/build.log || { echo "build failed"; exit 1; }
$PY src/c_fit.py disp s17 mil owl radar d117e > logs/fit_rest.log 2>&1 || { echo "fit_rest failed"; exit 1; }
$PY src/c_univar.py > logs/univar.log 2>&1 &
while pgrep -f "src/c_build_x.py" > /dev/null; do sleep 20; done
grep -q DONE logs/build_x.log && $PY src/c_fit.py d117x > logs/fit_x.log 2>&1
wait
$PY src/c_combo.py > logs/combo.log 2>&1 || { echo "combo failed"; exit 1; }
$PY src/c_eval.py > logs/eval.log 2>&1 || { echo "eval failed"; exit 1; }
$PY src/c_tables.py > logs/tables.log 2>&1
echo CHAIN_DONE
