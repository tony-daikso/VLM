#!/bin/bash
#SBATCH -A MST113181
#SBATCH -p normal
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=200G
#SBATCH -o /work/james128333/Tony/fibrosis_mil/logs/slurm_%j.out
# fibrosis grey-zone experiment: MIL c1 5-fold CV (or final) with a relabelled train index.
# usage: sbatch -J gzB -t 01:15:00 gz_cv.sbatch <B|C> <cv|final>
# GPU logger is our own child; we wait ONLY on the python pid (never a bare wait), then kill the logger.
set -u
V=$1; MODE=$2
W=/work/james128333/Tony/fibrosis_mil
PY=/work/james128333/Tony/envs/ctft/bin/python
IDX=$W/shards/train_full_index_grey${V}.csv
CFG=full_c1_grey${V}
cd $W
# fail fast: index present, every case shard present, dev shard present for final
[ -f "$IDX" ] || { echo "FAIL missing $IDX"; exit 2; }
miss=$(tail -n +2 $IDX | cut -d, -f1 | while read v; do [ -f cases/$v.npy ] || echo $v; done | wc -l)
[ "$miss" = "0" ] || { echo "FAIL $miss case files missing"; exit 3; }
if [ "$MODE" = final ]; then [ -f shards/dev_x.npy ] || { echo "FAIL dev shard missing"; exit 4; }; fi
echo "data OK: $(($(wc -l < $IDX)-1)) cases, cfg $CFG mode $MODE"
export OMP_NUM_THREADS=4
T0=$(date +%s)
GL=$W/logs/gpu_${SLURM_JOB_ID}.csv
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv,noheader,nounits -l 30 > $GL &
LOGPID=$!
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
$PY $W/src/fm_train.py --mode $MODE --cfg $CFG --epochs 12 --n_train 128 --bs 8 --lr 1e-4 --lr_head 1e-3 --wd 1e-4 --drop 0.25 \
    --seed 0 --train_index $IDX --cases_dir cases --io_threads 8 &
TRPID=$!
wait $TRPID; RC=$?
kill $LOGPID 2>/dev/null
EL=$(( $(date +%s) - T0 ))
UT=$(awk -F', ' '{s+=$3; n++} END {if(n) printf "%.1f%% (n=%d)", s/n, n}' $GL)
UT2=$(awk -F', ' '$4>20000{s+=$3; n++} END {if(n) printf "%.1f%% (n=%d)", s/n, n}' $GL)
GH=$(awk -v e=$EL 'BEGIN{printf "%.3f", e/3600}'); NT=$(awk -v e=$EL 'BEGIN{printf "%.1f", e/3600*25}')
echo "| ${SLURM_JOB_ID} | greyzone ${V} ${MODE} c1 | ${SLURM_JOB_PARTITION} | 1 | ${EL}s | $GH | $NT | util all $UT ; util GPU-mem>20GB $UT2 | rc=$RC |" >> $W/logs/cost.md
echo "JOBEND rc=$RC gpu_h=$GH nt=$NT util=$UT busy=$UT2"
exit $RC
