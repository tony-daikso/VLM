#!/bin/bash
#SBATCH -J mx_inf
#SBATCH -A MST113181
#SBATCH -p normal
#SBATCH --gres=gpu:4
#SBATCH -c 48
#SBATCH --mem=400G
#SBATCH -t 04:00:00
#SBATCH -o /work/u3254574/Tony/nod_xres/det_mixft/logs/slurm_%j.out
# det5mix full extraction: train 15,420 ids, one process per GPU (shard = line % NG), sides in SIDES order (default "thin c5").
# Resumable (benchmark cases skipped). Set -t from the benchmark: sbatch -t HH:MM:SS ...; one side only: --export=ALL,SIDES=c5
source /work/u3254574/Tony/nod_xres/det_mixft/src/env_infer.sh
NG=$(nvidia-smi -L | wc -l)
echo "det5mix checkpoint_final md5 $(md5sum $MX_TASK/fold_0/checkpoint_final.pth | cut -d' ' -f1)"
gpu_log_start
TOT=0
for SIDE in ${SIDES:-thin c5}; do
  set_side $SIDE || exit 2
  precheck $IDS $SIDE || { echo "precheck $SIDE failed -> skip"; continue; }
  for g in $(seq 0 $((NG - 1))); do awk -v g=$g -v n=$NG 'NR % n == g' $IDS > $D/lists/shard_${TAG}_g$g.txt; done
  echo "$(date '+%F %T') start $SIDE ($TAG) on $NG GPUs"
  PIDS=""
  for g in $(seq 0 $((NG - 1))); do
    CUDA_VISIBLE_DEVICES=$g $PY $EXE --ids-file $D/lists/shard_${TAG}_g$g.txt --tag $TAG --shard g$g \
      --workers ${WORKERS:-8} --post-workers ${POSTW:-3} > $D/logs/extract_${TAG}_g${g}_${SLURM_JOB_ID}.log 2>&1 &
    PIDS="$PIDS $!"
  done
  wait $PIDS
  NP=$(ls $NE_OUT/$TAG/cases | grep -c '^train_.*[0-9]\.npz$')
  echo "$(date '+%F %T') end $SIDE: present npz $NP / 15420"; grep -h '"failed"' $NE_OUT/$TAG/logs/DONE_${TAG}_g*.json
  TOT=$((TOT + NP))
done
gpu_log_end "det5mix 特徵萃取 ${SIDES:-thin c5}（train 15,420 例/邊，${NG} GPU）" $TOT
echo ALLDONE
