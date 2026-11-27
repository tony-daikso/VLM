#!/bin/bash
cd /media/daikso/Tony/CT-rate/owl18/septal_5mm/E_dethead
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,power.draw --format=csv -l 30 > logs/nvsmi_pilot.csv &
NV=$!
/home/daikso/miniconda3/envs/radar/bin/python -W ignore src/e_train.py --fold 0 --epochs 6 --tag pilot_f0 --workers 6 --crops /home/daikso/Tony/septal_E_dethead_stage/crops > logs/pilot_f0.log 2>&1 &
TP=$!
wait $TP
kill $NV
echo EXIT >> logs/pilot_f0.log
