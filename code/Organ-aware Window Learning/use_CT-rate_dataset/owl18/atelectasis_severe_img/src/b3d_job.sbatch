#!/bin/bash
#SBATCH -J atel_b3d
#SBATCH -A MST113181
#SBATCH -o /work/james128333/Tony/atelectasis_severe_img/logs/slurm_%j.out
# usage: sbatch -p <part> --gres=gpu:G -c C --mem=M -t HH:MM:SS b3d_job.sbatch <purpose> <rate NT/GPU-h> "<args for worker 0>" ["<args for worker 1>" ...]
# one python worker per GPU (CUDA_VISIBLE_DEVICES=i); data copied once to node-local /dev/shm and shared by all workers.
# GPU logger is our own child; we wait ONLY on the worker pids (never a bare wait), then kill the logger.
W=/work/james128333/Tony/atelectasis_severe_img
PY=/work/james128333/Tony/envs/ctft/bin/python
PURPOSE=$1; RATE=$2; shift 2
NG=$#
export OMP_NUM_THREADS=2
T0=$(date +%s)
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv,noheader,nounits -l ${SMI_INT:-30} > $W/logs/gpu_${SLURM_JOB_ID}.csv &
LOGPID=$!
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
SHM=/dev/shm/atel_b3d_${SLURM_JOB_ID}; mkdir -p $SHM
cp $W/data/hu.u8 $W/data/lobe.u8 $W/data/labels_b.csv $SHM/ && echo "data -> shm $(( $(date +%s) - T0 ))s"
PIDS=()
i=0
for ARGS in "$@"; do
  # several runs on one GPU: separate them with '|' (run sequentially)
  ( IFS='|'; for A1 in $ARGS; do IFS=' '; CUDA_VISIBLE_DEVICES=$i $PY $W/src/b3d_train.py --data $SHM $A1 || exit 1; done ) > $W/logs/w_${SLURM_JOB_ID}_$i.log 2>&1 &
  PIDS+=($!); i=$((i+1))
done
RC=0
for P in "${PIDS[@]}"; do wait $P || RC=$?; done
kill $LOGPID 2>/dev/null
rm -rf $SHM
EL=$(( $(date +%s) - T0 ))
UT=$(awk -F', ' '{s+=$3; n++} END {printf "%.1f%% (n=%d)", s/n, n}' $W/logs/gpu_${SLURM_JOB_ID}.csv)
PER=$(awk -F', ' '{s[$2]+=$3; n[$2]++} END {for (g in s) printf "gpu%s %.1f%% ", g, s[g]/n[g]}' $W/logs/gpu_${SLURM_JOB_ID}.csv)
GH=$(awk -v e=$EL -v g=$NG 'BEGIN{printf "%.3f", e/3600*g}'); NT=$(awk -v e=$EL -v g=$NG -v r=$RATE 'BEGIN{printf "%.1f", e/3600*g*r}')
echo "| ${SLURM_JOB_ID} | $PURPOSE | ${SLURM_JOB_PARTITION} | $NG | ${EL}s | $GH | $NT | util all $UT ; $PER | rc=$RC |" >> $W/logs/cost.md
echo "JOBEND rc=$RC gpu_h=$GH nt=$NT util=$UT per=$PER"
