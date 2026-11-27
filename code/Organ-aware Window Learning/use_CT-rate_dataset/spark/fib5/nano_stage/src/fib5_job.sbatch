#!/bin/bash
#SBATCH -J fib5_mil
#SBATCH -A MST113181
#SBATCH -p normal
#SBATCH --gres=gpu:1
#SBATCH -c 12
#SBATCH --mem=200G
#SBATCH -o /work/u3254574/Tony/fib5/logs/slurm_%j.out
# usage: sbatch -t HH:MM:SS fib5_job.sbatch <purpose> <driver.sh under src/>
# fibrosis MIL, 5 mm-compliant (patch cache built on Spark/CT-rate CPUs; NO preprocessing in this job, only npy loading + training).
# GPU logger (nvidia-smi every 10 s) is our own child; we wait ONLY on the driver pid (never a bare wait), then kill the logger.
W=/work/u3254574/Tony/fib5
export PY=/work/u3254574/Tony/envs/bxmil/bin/python
export OMP_NUM_THREADS=4
PURPOSE=$1
T0=$(date +%s)
nvidia-smi --query-gpu=timestamp,index,name,utilization.gpu,memory.used --format=csv,noheader,nounits -l 10 > $W/logs/gpu_${SLURM_JOB_ID}.csv &
LOGPID=$!
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
bash $W/src/$2 &
TRPID=$!
wait $TRPID; RC=$?
kill $LOGPID 2>/dev/null
EL=$(( $(date +%s) - T0 ))
GPUNAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
RATE=25; case "$GPUNAME" in *H200*) RATE=30;; esac
UT=$(awk -F', ' '{s+=$4; n++} END {if(n) printf "%.1f%% (n=%d)", s/n, n}' $W/logs/gpu_${SLURM_JOB_ID}.csv)
UT2=$(awk -F', ' '$5>5000{s+=$4; n++} END {if(n) printf "%.1f%% (n=%d)", s/n, n}' $W/logs/gpu_${SLURM_JOB_ID}.csv)
GH=$(awk -v e=$EL 'BEGIN{printf "%.3f", e/3600}'); NT=$(awk -v e=$EL -v r=$RATE 'BEGIN{printf "%.1f", e/3600*r}')
echo "| ${SLURM_JOB_ID} | $PURPOSE | ${SLURM_JOB_PARTITION} | $GPUNAME | 1 | ${EL}s | $GH | $NT | util all $UT ; util after data load $UT2 | rc=$RC |" >> $W/logs/cost.md
echo "JOBEND rc=$RC gpu_h=$GH nt=$NT util=$UT after_load=$UT2"
