#!/bin/bash
#SBATCH -J fib_mil
#SBATCH -A MST113181
#SBATCH -p normal
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=120G
#SBATCH -o /work/james128333/Tony/fibrosis_mil/logs/slurm_%j.out
# usage: sbatch -t HH:MM:SS fm_job.sbatch <purpose> <fm_train.py args...>
# GPU logger is our own child; we wait ONLY on the python pid (never a bare wait), then kill the logger.
W=/work/james128333/Tony/fibrosis_mil
PY=/work/james128333/Tony/envs/ctft/bin/python
export OMP_NUM_THREADS=4
PURPOSE=$1; shift
T0=$(date +%s)
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv,noheader,nounits -l ${SMI_INT:-30} > $W/logs/gpu_${SLURM_JOB_ID}.csv &
LOGPID=$!
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
$PY $W/src/fm_train.py "$@" &
TRPID=$!
wait $TRPID; RC=$?
kill $LOGPID 2>/dev/null
EL=$(( $(date +%s) - T0 ))
UT=$(awk -F', ' '{s+=$3; n++} END {printf "%.1f%% (n=%d)", s/n, n}' $W/logs/gpu_${SLURM_JOB_ID}.csv)
UT2=$(awk -F', ' '$4>20000{s+=$3; n++} END {if(n) printf "%.1f%% (n=%d)", s/n, n}' $W/logs/gpu_${SLURM_JOB_ID}.csv)
GH=$(awk -v e=$EL 'BEGIN{printf "%.3f", e/3600}'); NT=$(awk -v e=$EL 'BEGIN{printf "%.1f", e/3600*25}')
echo "| ${SLURM_JOB_ID} | $PURPOSE | ${SLURM_JOB_PARTITION} | 1 | ${EL}s | $GH | $NT | util all $UT ; util after data load $UT2 | rc=$RC |" >> $W/logs/cost.md
echo "JOBEND rc=$RC gpu_h=$GH nt=$NT util=$UT after_load=$UT2"
