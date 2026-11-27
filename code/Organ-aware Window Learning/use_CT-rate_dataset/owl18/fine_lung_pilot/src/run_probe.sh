#!/bin/bash
# cache tokens + run the pilot probe (all 4 lung findings). log: logs/probe.log, done marker logs/PROBE_DONE
cd /media/daikso/Tony/CT-rate/owl18/fine_lung_pilot
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
PY=/home/daikso/miniconda3/envs/radar/bin/python
T0=$(date +%s)
$PY src/probe_fine.py cache || { echo CACHE_FAIL; exit 1; }
$PY src/probe_fine.py run || { echo RUN_FAIL; exit 1; }
echo "PROBE_DONE $(( $(date +%s) - T0 ))s" | tee logs/PROBE_DONE
