#!/bin/bash
# TS 3080 benchmark: 10 subset cases, effusion + nodules (+ lung_vessels = original Dataset117 for reference), GPU util logged every 1 s
cd /media/daikso/Tony/CT-rate/owl18/mosaic_5mm/G_dethead
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv -l 1 > logs/ts_bench_gpu.csv &
SMI=$!
OMP_NUM_THREADS=2 nice -n 10 ~/miniconda3/envs/radar/bin/python -W ignore -B src/g_ts_run.py --ids-file work/ids_bench_ts.txt --tasks pleural_pericard_effusion,lung_nodules,lung_vessels --out work/ts_bench.jsonl > logs/ts_bench.log 2>&1
kill $SMI
date > work/DONE_ts_bench
