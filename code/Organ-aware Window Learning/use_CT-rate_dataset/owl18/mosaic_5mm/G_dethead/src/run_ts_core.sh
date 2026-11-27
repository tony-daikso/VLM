#!/bin/bash
# TS effusion + nodules on vol5 for the core tier (1,600 = 800 pairs, random pair order so any prefix is a random pair sample); 3080; GPU util logged every 5 s
cd /media/daikso/Tony/CT-rate/owl18/mosaic_5mm/G_dethead
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv -l 5 > logs/ts_core_gpu.csv &
SMI=$!
OMP_NUM_THREADS=2 nice -n 10 ~/miniconda3/envs/radar/bin/python -W ignore -B src/g_ts_run.py --ids-file work/ids_ts_core.txt --tasks pleural_pericard_effusion,lung_nodules --out work/feat_ts_core.jsonl > logs/ts_core.log 2>&1
kill $SMI
date > work/DONE_ts_core
