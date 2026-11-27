#!/bin/bash
#SBATCH -J xres_extr
#SBATCH -A MST113181
#SBATCH -p normal
#SBATCH --gres=gpu:4
#SBATCH -c 48
#SBATCH --mem=400G
#SBATCH -t 04:00:00
#SBATCH -o /work/u3254574/Tony/nod_xres/det_infer/logs/slurm_%j.out
# nod_xres B group: full THIN-input extraction, train 15,420 ids, one process per GPU (shard = line % NG), detectors in
# DETS order (default "d913 det5v2", sequential). Resumable: cases already in feats_thin/<tag>/cases (benchmark) are skipped.
# Set -t from the benchmark (e.g. sbatch -t 03:00:00 ...); one detector only: sbatch --export=ALL,DETS=det5v2 ...
# usage: sbatch /work/u3254574/Tony/nod_xres/det_infer/src/extract_4gpu.sbatch
source /work/u3254574/Tony/nod_xres/det_infer/src/env.sh
L=$D/lists/train_ids.txt
precheck_thin $L || exit 1
NG=$(nvidia-smi -L | wc -l)
gpu_log_start
TOT=0
for DET in ${DETS:-d913 det5v2}; do
  set_det $DET || exit 2
  for g in $(seq 0 $((NG - 1))); do awk -v g=$g -v n=$NG 'NR % n == g' $L > $D/lists/shard_${TAG}_g$g.txt; done
  echo "$(date '+%F %T') start $DET ($TAG) on $NG GPUs"
  PIDS=""
  for g in $(seq 0 $((NG - 1))); do
    CUDA_VISIBLE_DEVICES=$g $PY $D/src/xres_extract.py --ids-file $D/lists/shard_${TAG}_g$g.txt --tag $TAG --shard g$g \
      --workers ${WORKERS:-8} --post-workers ${POSTW:-3} > $D/logs/extract_${TAG}_g${g}_${SLURM_JOB_ID}.log 2>&1 &
    PIDS="$PIDS $!"
  done
  wait $PIDS
  NP=$(ls $NE_OUT/$TAG/cases | grep -c '^train_.*[0-9]\.npz$')
  echo "$(date '+%F %T') end $DET: present npz $NP / 15420"; grep -h '"failed"' $NE_OUT/$TAG/logs/DONE_${TAG}_g*.json
  TOT=$((TOT + NP))
done
gpu_log_end "nod_xres 薄切特徵萃取 ${DETS:-d913 det5v2}（train 15,420 例/顆，${NG} GPU）" $TOT
echo ALLDONE
