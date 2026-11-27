#!/bin/bash
#SBATCH -J htrunk_bench
#SBATCH -A MST113181
#SBATCH -p dev
#SBATCH --gres=gpu:1
#SBATCH -c 12
#SBATCH -t 00:50:00
#SBATCH -o /work/u3254574/Tony/hiatal_hernia_5mm/H_trunk/bench/slurm_%j.out
# H_trunk: 1-H100 speed benchmark of TotalSegmentator trunk_cavities (task 343, 1.5 mm, no --fast) on 30 CT-RATE train cases (5 mm vol5 only)
# phases: A = CLI per case (first 15 ids) | B = python_api loop, 1 process (30 ids) | C = python_api, 3 processes sharing the GPU (30 ids)
W=/work/u3254574/Tony
B=$W/hiatal_hernia_5mm/H_trunk/bench
PY=$W/envs/nod5/bin/python
export TOTALSEG_HOME_DIR=$W/totalseg_home
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
cd $B
T0=$(date +%s)
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader,nounits -l 5 > $B/gpu.csv &
GPULOG=$!
# CPU sampler: sum of %CPU of this user's processes on the node every 5 s (100 = 1 core; job has 12 cores)
( top -b -d 5 -u u3254574 | awk '/^top -/{if(n) {print t, s; fflush()} t=$3; s=0; n=1} $1 ~ /^[0-9]+$/ {s+=$9}' ) > $B/cpu_top.txt &
CPULOG=$!
head -n 15 bench_ids.txt > ids15.txt
ph() { echo "$1 $(date +%s)" >> $B/phases.txt; }
: > $B/phases.txt
ph A_start
$PY src/bench_ts.py --mode cli --ids ids15.txt --tag cli --nr 6 --ns 4 > log_cli.txt 2>&1 &
P=$!; wait $P
ph A_end; ph B_start
$PY src/bench_ts.py --mode api --ids bench_ids.txt --tag api1 --nr 6 --ns 4 > log_api1.txt 2>&1 &
P=$!; wait $P
ph B_end; ph C_start
PIDS=""
for k in 0 1 2; do
  $PY src/bench_ts.py --mode api --ids bench_ids.txt --tag api3 --shard $k/3 --nr 4 --ns 2 > log_api3_s$k.txt 2>&1 &
  PIDS="$PIDS $!"
done
wait $PIDS
ph C_end
kill $GPULOG $CPULOG 2>/dev/null; pkill -u u3254574 -x top 2>/dev/null
EL=$(( $(date +%s) - T0 ))
echo "JOBEND elapsed_s=$EL gpu_h=$(awk -v e=$EL 'BEGIN{printf "%.3f", e/3600}') NT=$(awk -v e=$EL 'BEGIN{printf "%.1f", e/3600*25}')"
$PY src/check_masks.py > check_masks.txt 2>&1
echo ALLDONE
