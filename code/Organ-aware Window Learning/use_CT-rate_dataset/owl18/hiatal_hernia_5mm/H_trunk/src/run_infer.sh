#!/bin/bash
# H_trunk pilot: GPU monitor (5 s csv) + h_infer.py; monitor is killed when inference ends.
H=$HOME/Desktop/Tony/hiatal_hernia_5mm/H_trunk
export TOTALSEG_HOME_DIR=$HOME/Desktop/Tony/totalseg_home
export OMP_NUM_THREADS=4
cd $H
nvidia-smi --query-gpu=timestamp,utilization.gpu,power.draw,temperature.gpu,clocks.sm --format=csv -l 5 >> logs/gpu_monitor.csv 2>&1 &
MON=$!
echo $MON > logs/gpu_monitor.pid
$HOME/Desktop/Tony/radar_env/bin/python src/h_infer.py "$@"
RC=$?
kill $MON 2>/dev/null
echo "exit $RC $(date -Is)" >> logs/infer_exit.txt
