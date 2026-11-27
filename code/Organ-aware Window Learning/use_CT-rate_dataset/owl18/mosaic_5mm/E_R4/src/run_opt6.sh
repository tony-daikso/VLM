#!/bin/bash
# E_R4 opt6_radar queue on CT-rate CPU: 3 lanes, nice 10, OMP 2 threads each.
cd /media/daikso/Tony/CT-rate/owl18/mosaic_5mm/E_R4
PY=/home/daikso/miniconda3/envs/radar/bin/python
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PY
grep -v '^#' src/queue_opt6.txt | grep . | xargs -P 3 -I{} bash -c 'n=$(echo "{}" | awk "{print \$2}"); /usr/bin/time -f "%e s wall %M KB" nice -n 10 $PY -B src/e1_opt6.py {} > logs/opt6_$n.log 2>&1'
echo "OPT6_DONE $(date)" >> logs/queue.log
