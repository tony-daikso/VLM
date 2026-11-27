#!/bin/bash
#SBATCH -J htrunk_bench2
#SBATCH -A MST113181
#SBATCH -p dev
#SBATCH --gres=gpu:1
#SBATCH -c 12
#SBATCH -t 00:40:00
#SBATCH -o /work/u3254574/Tony/hiatal_hernia_5mm/H_trunk/bench/slurm_%j.out
# H_trunk benchmark part 2 (part 1 = job 499495: CLI per case, done; its python_api phase failed on a missing __main__ guard)
# phases: B = python_api loop, 1 process (30 ids) | C = model loaded once (pred), 1 process (30 ids) | D = pred, 3 processes sharing the GPU (30 ids)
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
ph B_start
$PY src/bench_ts.py --mode api --ids bench_ids.txt --tag api1 --nr 6 --ns 4 > log_api1.txt 2>&1 &
P=$!; wait $P
ph B_end; ph C_start
$PY src/bench_ts.py --mode pred --ids bench_ids.txt --tag pred1 --nr 8 > log_pred1.txt 2>&1 &
P=$!; wait $P
ph C_end; ph D_start
PIDS=""
for k in 0 1 2; do
  $PY src/bench_ts.py --mode pred --ids bench_ids.txt --tag pred3 --shard $k/3 --nr 4 > log_pred3_s$k.txt 2>&1 &
  PIDS="$PIDS $!"
done
wait $PIDS
ph D_end
kill $GPULOG $CPULOG 2>/dev/null; pkill -u u3254574 -x top 2>/dev/null
EL=$(( $(date +%s) - T0 ))
echo "JOBEND elapsed_s=$EL gpu_h=$(awk -v e=$EL 'BEGIN{printf "%.3f", e/3600}') NT=$(awk -v e=$EL 'BEGIN{printf "%.1f", e/3600*25}')"
$PY src/check_masks.py > check_masks.txt 2>&1
echo ALLDONE
