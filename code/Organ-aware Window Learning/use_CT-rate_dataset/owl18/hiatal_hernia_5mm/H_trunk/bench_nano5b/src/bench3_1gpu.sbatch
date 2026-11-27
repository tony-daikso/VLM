#!/bin/bash
#SBATCH -J htrunk_bench3
#SBATCH -A MST113181
#SBATCH -p dev
#SBATCH --gres=gpu:1
#SBATCH -c 12
#SBATCH -t 00:20:00
#SBATCH -o /work/u3254574/Tony/hiatal_hernia_5mm/H_trunk/bench/slurm_%j.out
# H_trunk benchmark part 2 (part 1 = job 499495: CLI per case, done; its python_api phase failed on a missing __main__ guard)
# part 3: pred mode fixed to TS default (float input, nearest resample back); E = 6 processes, F = 10 processes sharing 1 GPU (30 ids each)
W=/work/u3254574/Tony
B=$W/hiatal_hernia_5mm/H_trunk/bench
PY=$W/envs/nod5/bin/python
export TOTALSEG_HOME_DIR=$W/totalseg_home
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
cd $B
J=$SLURM_JOB_ID
T0=$(date +%s)
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader,nounits -l 5 > $B/gpu_$J.csv &
GPULOG=$!
( top -b -d 5 -u u3254574 | awk '/^top -/{if(n) {print t, s; fflush()} t=$3; s=0; n=1} $1 ~ /^[0-9]+$/ {s+=$9}' ) > $B/cpu_top_$J.txt &
CPULOG=$!
ph() { echo "$1 $(date +%s)" >> $B/phases_$J.txt; }
: > $B/phases_$J.txt
ph E_start
PIDS=""
for k in 0 1 2 3 4 5; do
  $PY src/bench_ts.py --mode pred --ids bench_ids.txt --tag pred6 --shard $k/6 --nr 2 > log_pred6_s$k.txt 2>&1 &
  PIDS="$PIDS $!"
done
wait $PIDS
ph E_end; ph F_start
PIDS=""
for k in 0 1 2 3 4 5 6 7 8 9; do
  $PY src/bench_ts.py --mode pred --ids bench_ids.txt --tag pred10 --shard $k/10 --nr 1 > log_pred10_s$k.txt 2>&1 &
  PIDS="$PIDS $!"
done
wait $PIDS
ph F_end
kill $GPULOG $CPULOG 2>/dev/null; pkill -u u3254574 -x top 2>/dev/null
EL=$(( $(date +%s) - T0 ))
echo "JOBEND elapsed_s=$EL gpu_h=$(awk -v e=$EL 'BEGIN{printf "%.3f", e/3600}') NT=$(awk -v e=$EL 'BEGIN{printf "%.1f", e/3600*25}')"
$PY src/check_masks.py > check_masks.txt 2>&1
echo ALLDONE
