#!/bin/bash
# G_r4 heads_a runner (CT-rate CPU). usage: nohup bash g_a_run.sh [lanes] [threads] > ../logs/g_a_run.log 2>&1 &
G=/media/daikso/Tony/CT-rate/owl18/hiatal_hernia_5mm/G_r4
PY=/home/daikso/miniconda3/envs/radar/bin/python
L=${1:-2}; T=${2:-3}
export OMP_NUM_THREADS=$T MKL_NUM_THREADS=$T OPENBLAS_NUM_THREADS=$T PYTHONDONTWRITEBYTECODE=1 PY G
cd $G/src
echo "START $(date) lanes=$L threads=$T"
$PY g_a_heads.py prep > $G/logs/g_a_prep.log 2>&1 || { echo PREP_FAIL; exit 1; }
printf "%s\n" w0 w0_lb age lb_kg kg_age unm05 unm025 | xargs -P $L -I{} bash -c \
  '/usr/bin/time -f "%e s wall %M KB" nice -n 10 $PY g_a_heads.py head {} > $G/logs/g_a_{}.log 2>&1; echo "done {} $(date)"'
$PY g_a_heads.py collect > $G/logs/g_a_collect.log 2>&1
echo "ALL_DONE $(date)"
