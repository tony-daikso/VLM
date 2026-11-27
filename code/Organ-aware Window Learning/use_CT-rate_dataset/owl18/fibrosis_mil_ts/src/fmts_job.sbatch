#!/bin/bash
#SBATCH -J fibts
#SBATCH -A MST113181
#SBATCH --gres=gpu:1
#SBATCH -c 12
#SBATCH --mem=200G
#SBATCH -o /work/james128333/Tony/fibrosis_mil_ts/logs/slurm_%j.out
# usage: sbatch -p <dev|normal> -t HH:MM:SS fmts_job.sbatch "<purpose>" <fmts_train.py args...>
# nvidia-smi logger (30 s) is our own child; we wait ONLY on the python pid (never a bare wait), then kill the logger.
set -euo pipefail
W=/work/james128333/Tony/fibrosis_mil_ts
PY=/work/james128333/Tony/envs/ctft/bin/python
export OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PURPOSE=$1; shift
T0=$(date +%s)
GL=$W/logs/gpu_${SLURM_JOB_ID}.csv
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv,noheader,nounits -l 30 > $GL &
LOGPID=$!
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
$PY $W/src/fmts_train.py "$@" &
TRPID=$!
RC=0; wait $TRPID || RC=$?
kill $LOGPID 2>/dev/null || true
EL=$(( $(date +%s) - T0 ))
RATE=30; [ "$SLURM_JOB_PARTITION" = "normal" ] && RATE=25; [ "$SLURM_JOB_PARTITION" = "dev" ] && RATE=25
UT=$(awk -F', ' '{s+=$3; n++} END {if(n) printf "%.1f%% (n=%d)", s/n, n}' $GL)
UT2=$(awk -F', ' '$4>20000{s+=$3; n++} END {if(n) printf "%.1f%% (n=%d)", s/n, n; else printf "n=0"}' $GL)
GH=$(awk -v e=$EL 'BEGIN{printf "%.3f", e/3600}'); NT=$(awk -v e=$EL -v r=$RATE 'BEGIN{printf "%.1f", e/3600*r}')
echo "| ${SLURM_JOB_ID} | $PURPOSE | ${SLURM_JOB_PARTITION} | 1 | ${EL}s | $GH | $NT | util all $UT ; util GPU-mem>20GB $UT2 | rc=$RC |" >> $W/logs/cost.md
echo "JOBEND rc=$RC gpu_h=$GH nt=$NT util=$UT busy=$UT2"
exit $RC
