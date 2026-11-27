#!/bin/bash
# E_dethead 完整 5 折 OOF（固定 pilot 設定，不調參）＋ 全 train refit → dev（只跑一次）
cd /media/daikso/Tony/CT-rate/owl18/septal_5mm/E_dethead
CR=/home/daikso/Tony/septal_E_dethead_stage/crops
PY=/home/daikso/miniconda3/envs/radar/bin/python
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,power.draw --format=csv -l 30 > logs/nvsmi_full.csv &
NV=$!
for k in 0 1 2 3 4; do
  $PY -W ignore src/e_train.py --fold $k --epochs 6 --tag full5 --workers 6 --crops $CR > logs/full5_fold$k.log 2>&1 &
  TP=$!; wait $TP
  grep -q DONE logs/full5_fold$k.log || { echo "FAIL fold $k" >> logs/full5_status.log; kill $NV; exit 1; }
  echo "fold $k done $(date)" >> logs/full5_status.log
done
$PY -W ignore src/e_train.py --all-train --predict-dev --epochs 6 --tag refit_all --workers 6 --crops $CR > logs/refit_all.log 2>&1 &
TP=$!; wait $TP
echo "refit done $(date)" >> logs/full5_status.log
kill $NV
echo EXIT >> logs/full5_status.log
