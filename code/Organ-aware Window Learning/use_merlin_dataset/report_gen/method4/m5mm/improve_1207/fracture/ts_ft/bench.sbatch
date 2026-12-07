#!/bin/bash
#SBATCH -p p01 -x cnode2-001 --gres=gpu:1 -c 16 --mem=64G -t 00:30:00
source /mnt/home/tony.tu/Tony/merlin_m4/env/m5/bin/activate
cd /mnt/home/tony.tu/Tony/merlin_m4/fracture_improve/ts_ft
nvidia-smi -L
( while true; do nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader >> bench_util.log; sleep 2; done ) &
for cfg in "2 full 8" "4 full 12" "4 last2 12"; do python tsft_bench.py $cfg 2>&1 | grep -vE "^\s*$" | grep -E "RESULT|gpu|Error|train"; done
