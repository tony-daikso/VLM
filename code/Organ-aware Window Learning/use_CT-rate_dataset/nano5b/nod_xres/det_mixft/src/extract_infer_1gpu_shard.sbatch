#!/bin/bash
#SBATCH -J mx_inf_sh
#SBATCH -A MST113181
#SBATCH -p normal
#SBATCH --gres=gpu:1
#SBATCH -c 12
#SBATCH --mem=200G
#SBATCH -t 03:15:00
#SBATCH -o /work/u3254574/Tony/nod_xres/det_mixft/logs/slurm_%j.out
# det5mix extraction, ONE shard of NSH on 1 GPU (= det_infer/src/extract_1gpu_shard.sbatch pattern). SHARD=0..NSH-1 takes
# train_ids lines with (line_no - 1) % NSH == SHARD; sides SIDES (default "thin c5", sequential). Resumable: cases already in
# feats_<side>/<tag>/cases (benchmark 200, earlier runs) are skipped. Set -t from the benchmark (+35 %).
# usage: for s in 0 1 2 3; do sbatch -t HH:MM:SS --export=ALL,SHARD=$s,NSH=4 extract_infer_1gpu_shard.sbatch; done
source /work/u3254574/Tony/nod_xres/det_mixft/src/env_infer.sh
NSH=${NSH:-4}
[[ "$SHARD" =~ ^[0-9]+$ ]] && [ "$SHARD" -lt "$NSH" ] || { echo "SHARD must be 0..$((NSH - 1))"; exit 2; }
SL=$D/lists/shard1g_n${NSH}_s${SHARD}.txt
awk -v g=$SHARD -v n=$NSH '(NR - 1) % n == g' $IDS > $SL
echo "node $(hostname) CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"; nvidia-smi --query-gpu=name,utilization.gpu,memory.used --format=csv,noheader
$PY -c "import torch; assert torch.cuda.is_available(), 'no CUDA'; x = torch.ones(1024, 1024, device='cuda'); print('cuda ok', torch.cuda.get_device_name(0), float((x @ x).sum()))" || { echo "CUDA preflight failed on $(hostname) -> exit 1 (resubmit with --exclude=$(hostname))"; exit 1; }
echo "det5mix checkpoint_final md5 $(md5sum $MX_TASK/fold_0/checkpoint_final.pth | cut -d' ' -f1)"
gpu_log_start
TOT=0; BAD=0
for SIDE in ${SIDES:-thin c5}; do
  set_side $SIDE || exit 2
  precheck $SL $SIDE || { echo "precheck $SIDE failed"; BAD=1; continue; }
  NB=$(while read i; do [ -f $NE_OUT/$TAG/cases/$i.npz ] && echo; done < $SL | wc -l)
  echo "$(date '+%F %T') start $SIDE ($TAG) shard $SHARD/$NSH: $(wc -l < $SL) ids, $NB already present"
  $PY $EXE --ids-file $SL --tag $TAG --shard n${NSH}s${SHARD} --workers ${WORKERS:-8} --post-workers ${POSTW:-3} \
    > $D/logs/extract_${TAG}_n${NSH}s${SHARD}_${SLURM_JOB_ID}.log 2>&1 &
  PID=$!; wait $PID; RC=$?; [ $RC = 0 ] || BAD=1
  NA=$(while read i; do [ -f $NE_OUT/$TAG/cases/$i.npz ] && echo; done < $SL | wc -l)
  echo "$(date '+%F %T') end $SIDE rc=$RC shard $SHARD present $NA / $(wc -l < $SL)"; grep -h '"failed"' $NE_OUT/$TAG/logs/DONE_${TAG}_n${NSH}s${SHARD}.json
  [ $NA = $(wc -l < $SL) ] || BAD=1
  TOT=$((TOT + NA - NB))
done
gpu_log_end "det5mix 特徵萃取 shard $SHARD/$NSH ${SIDES:-thin c5}（1 GPU）" $TOT
awk -F', ' 'NR>6 {s+=$3; n++} END {printf "util(after warm-up) mean %.1f%% over %d samples\n", s/n, n}' $D/logs/gpu_${SLURM_JOB_ID}.csv
[ $BAD = 0 ] || { echo "an extraction step failed or shard incomplete -> exit 1"; exit 1; }
echo ALLDONE
