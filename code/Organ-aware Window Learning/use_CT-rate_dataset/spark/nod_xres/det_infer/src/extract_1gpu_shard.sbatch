#!/bin/bash
#SBATCH -J xres_sh
#SBATCH -A MST113181
#SBATCH -p normal
#SBATCH --gres=gpu:1
#SBATCH -c 12
#SBATCH --mem=200G
#SBATCH -t 03:15:00
#SBATCH -o /work/u3254574/Tony/nod_xres/det_infer/logs/slurm_%j.out
# nod_xres B group: THIN-input extraction, ONE shard of four on 1 GPU (alternative to extract_4gpu.sbatch).
# SHARD=0..3 takes train_ids lines with (line_no - 1) % 4 == SHARD (= the 4-GPU split); detectors DETS (default "d913 det5v2").
# Same output as the 4-GPU version (feats_thin/<tag>/cases); resumable: cases already present (benchmark 200, earlier runs) are skipped.
# usage: for s in 0 1 2 3; do sbatch --export=ALL,SHARD=$s /work/u3254574/Tony/nod_xres/det_infer/src/extract_1gpu_shard.sbatch; done
source /work/u3254574/Tony/nod_xres/det_infer/src/env.sh
case "$SHARD" in 0|1|2|3) ;; *) echo "SHARD must be 0..3"; exit 2 ;; esac
L=$D/lists/train_ids.txt
SL=$D/lists/shard1g_s${SHARD}.txt
awk -v g=$SHARD 'NR % 4 == (g + 1) % 4' $L > $SL
precheck_thin $SL || exit 1
echo "node $(hostname) CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"; nvidia-smi --query-gpu=name,utilization.gpu,memory.used --format=csv,noheader
$PY -c "import torch; assert torch.cuda.is_available(), 'no CUDA'; x = torch.ones(1024, 1024, device='cuda'); print('cuda ok', torch.cuda.get_device_name(0), float((x @ x).sum()))"   || { echo "CUDA preflight failed on $(hostname) -> exit 1 (resubmit with --exclude=$(hostname))"; exit 1; }
gpu_log_start
TOT=0; BAD=0
for DET in ${DETS:-d913 det5v2}; do
  set_det $DET || exit 2
  NB=$(while read i; do [ -f $NE_OUT/$TAG/cases/$i.npz ] && echo; done < $SL | wc -l)
  echo "$(date '+%F %T') start $DET ($TAG) shard $SHARD: $(wc -l < $SL) ids, $NB already present"
  $PY $D/src/xres_extract.py --ids-file $SL --tag $TAG --shard s${SHARD} --workers ${WORKERS:-8} --post-workers ${POSTW:-3} \
    > $D/logs/extract_${TAG}_s${SHARD}_${SLURM_JOB_ID}.log 2>&1 &
  PID=$!; wait $PID; RC=$?; [ $RC = 0 ] || BAD=1
  NA=$(while read i; do [ -f $NE_OUT/$TAG/cases/$i.npz ] && echo; done < $SL | wc -l)
  echo "$(date '+%F %T') end $DET rc=$RC shard $SHARD present $NA / $(wc -l < $SL)"; grep -h '"failed"' $NE_OUT/$TAG/logs/DONE_${TAG}_s${SHARD}.json
  TOT=$((TOT + NA - NB))
done
gpu_log_end "nod_xres 薄切特徵萃取 shard $SHARD ${DETS:-d913 det5v2}（1 GPU）" $TOT
awk -F', ' 'NR>6 {s+=$3; n++} END {printf "util(after warm-up) mean %.1f%% over %d samples\n", s/n, n}' $D/logs/gpu_${SLURM_JOB_ID}.csv
[ $BAD = 0 ] || { echo "an extraction step failed -> exit 1"; exit 1; }
echo ALLDONE
