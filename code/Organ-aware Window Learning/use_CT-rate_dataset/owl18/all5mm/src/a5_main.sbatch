#!/bin/bash
#SBATCH -J a5_main
#SBATCH -A MST113181
#SBATCH -p normal
#SBATCH --gres=gpu:1
#SBATCH -c 12
#SBATCH --mem=200G
#SBATCH -t 16:00:00
#SBATCH -o /work/james128333/Tony/all5mm/logs/slurm_%j.out
# all5mm production (1 GPU, K=8 processes, ts_lean, in-plane bin): every train+dev id, streaming as vol5/ arrives (relay);
# input deleted after a case is fully done; ends when all ids are done/failed or 15 min idle after both TRANSFER_DONE flags.
set -euo pipefail
R=/work/james128333/Tony/all5mm
PY=/work/james128333/Tony/envs/ctft/bin/python
export A5_ROOT=$R TOTALSEG_HOME_DIR=$R/ts_home nnUNet_raw=/tmp nnUNet_preprocessed=/tmp nnUNet_results=$R/ts_home/nnunet/results
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 BLOSC_NTHREADS=2 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
J=$SLURM_JOB_ID; L=$R/logs; K=${A5_K:-8}; T0=$(date +%s)
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv,noheader,nounits -l 30 > $L/gpu_main_$J.csv &
GL=$!
( while true; do echo "$(date +%T) $(cat /proc/loadavg)"; sleep 60; done ) > $L/load_main_$J.txt &
LL=$!
pids=()
for i in $(seq 0 $((K-1))); do
  $PY $R/src/a5_gpu.py --ids-file ${A5_IDS:-$R/lists/ids_all.txt} --shard $i/$K --out $R/out --tag main${J}_s$i \
      --max-idle 900 --max-idle-hard 10800 --delete-input > $L/main_${J}_s$i.log 2>&1 &
  pids+=($!)
done
rc=0; for p in "${pids[@]}"; do wait $p || rc=1; done
kill $GL $LL 2>/dev/null || true
EL=$(( $(date +%s) - T0 ))
UTIL=$(awk -F', ' '{s+=$3; n++} END {printf "%.0f%%", s/n}' $L/gpu_main_$J.csv)
NOK=$(cat $R/out/logs/gpu_main${J}_s*.csv | grep -vc '^id,' || true)
echo "| $J | a5_main K=$K, $NOK cases, rc=$rc | $SLURM_JOB_PARTITION | 1 | $(date -u -d @$EL +%H:%M:%S) | $(awk -v e=$EL 'BEGIN{printf "%.3f", e/3600}') | $UTIL |" >> $L/cost.md
echo "JOBEND rc=$rc elapsed=$EL util=$UTIL ok=$NOK"
