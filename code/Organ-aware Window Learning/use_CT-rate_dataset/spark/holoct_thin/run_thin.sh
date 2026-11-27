#!/bin/bash
# Score each staged thin chunk with the SAME holoct_score.py / args as the nano5 5 mm run (kv, holo_binary+ask_yn, 36 q),
# out_dir shared + resumable; verify 3 on the first chunk only.  Deletes the chunk's raw files after scoring.
R=~/Desktop/Tony/holoct_thin
OUT=$R/outputs/thin_scores
export HF_HOME=$R/cache/hf TMPDIR=$R/tmp HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=16 PYTHONWARNINGS=ignore
mkdir -p $OUT $R/logs/chunks
nvidia-smi --query-gpu=timestamp,utilization.gpu,power.draw --format=csv -l 10 > $R/logs/nvsmi_thin.csv 2>&1 &
NV=$!
trap 'kill $NV 2>/dev/null' EXIT
T0=$(date +%s)
first=1
for L in $(ls $R/chunks/ids_*.txt | sort); do
  k=$(basename $L .txt); k=${k#ids_}
  [ -e $R/stage/$k.CONSUMED ] && { first=0; continue; }
  while [ ! -e $R/stage/$k.READY ]; do sleep 15; done
  V=0; [ $first = 1 ] && V=3
  $R/env/bin/python -u $R/code/holoct_score.py --manifest $R/stage/$k/manifest.csv --out_dir $OUT --repo $R/HoloCT \
     --weights $R/weights/HoloCT-8B --mode kv --templates holo_binary,ask_yn --verify $V --workers 2 --prefetch 1 \
     > $R/logs/chunks/score_$k.log 2>&1
  rc=$?
  cp $OUT/meta_shard0of1.json $R/logs/chunks/meta_$k.json 2>/dev/null
  done_n=$(cut -d, -f1 $OUT/scores_shard0of1.csv | sort -u | grep -cFx -f $L)
  echo "$(date +%T) chunk $k rc=$rc scored $done_n/$(wc -l < $L) elapsed $(( $(date +%s)-T0 ))s"
  if [ $rc = 0 ] && [ $done_n = $(wc -l < $L) ]; then
    rm -rf $R/stage/$k; rm -f $R/stage/$k.READY; touch $R/stage/$k.CONSUMED
  else
    echo "chunk $k not complete - stop (raw kept for resume)"; exit 1
  fi
  first=0
done
$R/env/bin/python $R/code/holoct_score.py --manifest $R/chunks/manifest_all.csv --out_dir $OUT --merge
echo "RUN_THIN_DONE elapsed $(( $(date +%s)-T0 ))s $(date)"
