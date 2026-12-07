#!/bin/bash
#SBATCH -J r4_bench
#SBATCH -p p01
#SBATCH --gres=gpu:h100:1
#SBATCH -x cnode2-001
#SBATCH -c 12
#SBATCH --mem=96G
#SBATCH -o /mnt/home/tony.tu/Tony/merlin_m4/fracture_improve/r4/logs/bench_%j.out
R=/mnt/home/tony.tu/Tony/merlin_m4/fracture_improve/r4
source /mnt/home/tony.tu/Tony/merlin_m4/env/m5_activate.sh
nvidia-smi --query-gpu=name --format=csv,noheader
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader -l 2 > $R/bench/gpu_util.csv &
GP=$!
python $R/code/radar5_extract.py --ids $R/bench/ids_bench200.txt --out $R/bench/out --workers 3
kill $GP
