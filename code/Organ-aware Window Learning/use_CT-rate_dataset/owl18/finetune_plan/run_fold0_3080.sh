#!/bin/bash
# Full-data TS297 tf2 fine-tune, fold 0 only, on the CT-rate RTX 3080 (10 GB).  Protocol: logs/full_fold0_protocol.md (+ amendment
# written by this script before training: chosen crop / cuDNN workspace cap, decided by a memory smoke only, never by scores).
# Code: f0_3080/ft_train.py (= A6000 ft_train.py + --ts / --encoder-src / --cudnn-ws-mb); eval: ft_eval_fold0.py (CT-rate copy, FT_ROOT/FT_SRC/FT_SPLIT).
# Data: CT-rate master cache /media/daikso/Tony/CT-rate/owl18/ft_cache (Tony ext4 HDD; never CTDATA).  test_locked never read.
# Preconditions (files / pids only, no command-line matching):
#   nodule_feats/logs/DONE_full.json exists, the extraction pid in nodule_feats/logs/full.pid is gone,
#   ft_cache/logs/DONE_traindev.json exists, 3080 has no compute process and < 600 MiB used.
#   (probe_full.py, CPU-mostly, may run at the same time.)
# usage: ./run_fold0_3080.sh            -> check preconditions once; abort if not met
#        ./run_fold0_3080.sh --wait     -> wait (poll files / pid / nvidia-smi every 5 min) until they are met
# stop: touch STOP_F0_3080 (driver) or runs/full_ts_C_f0/STOP (training stops after the current epoch).
cd /media/daikso/Tony/CT-rate/owl18/finetune_plan || exit 1
PY=/home/daikso/miniconda3/envs/radar/bin/python
O=/media/daikso/Tony/CT-rate/owl18
CACHE=$O/ft_cache; ENC=$O/src
TSM=/home/daikso/.totalsegmentator/nnunet/results/Dataset297_TotalSegmentator_total_3mm_1559subj/nnUNetTrainer_4000epochs_NoMirroring__nnUNetPlans__3d_fullres
NDONE=$O/nodule_feats/logs/DONE_full.json; NPIDF=$O/nodule_feats/logs/full.pid
OUT=runs/full_ts_C_f0; VRAM=9.5
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
log(){ echo "$(date '+%m-%d %H:%M:%S') $*" | tee -a logs/driver_fold0_3080.log; }
ready(){
  [ -f "$NDONE" ] || { echo "no DONE_full.json"; return 1; }
  np=$(tr -dc 0-9 < "$NPIDF" 2>/dev/null); [ -n "$np" ] && [ -d /proc/$np ] && { echo "extraction pid $np alive"; return 1; }
  [ -f $CACHE/logs/DONE_traindev.json ] || { echo "cache not done"; return 1; }
  apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l); used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
  [ "$apps" -eq 0 ] && [ "$used" -lt 600 ] || { echo "GPU busy: $apps apps, $used MiB used"; return 1; }
  return 0
}
log "driver pid $$ start ($*)"
for f in f0_3080/ft_train.py ft_eval_fold0.py evalsrc/probe_ctfm.py ft_labels_full.csv logs/full_fold0_protocol.md $TSM/plans.json $ENC/encoder.py; do [ -e "$f" ] || { log "missing $f"; exit 1; }; done
until why=$(ready); do
  [ "$1" = "--wait" ] || { log "preconditions not met: $why -> abort"; exit 1; }
  [ -f STOP_F0_3080 ] && { log "STOP_F0_3080"; exit 0; }
  sleep 300
done
log "preconditions met (DONE_full.json, extraction pid gone, cache done, GPU free)"
[ -f $OUT/dev_fold0.csv ] && { log "$OUT already finished -> only eval"; }
COMMON="--arch ts --input C --labels ft_labels_full.csv --cache $CACHE --ts $TSM --encoder-src $ENC --vram-gb $VRAM --workers 4"
# ---- 1) memory smoke ladder (12 optimizer steps on 120 rows + its own small eval); first config with no OOM and peak <= 8.8 GiB wins
CHOSEN=""
if [ ! -f $OUT/dev_fold0.csv ]; then
  for cfg in "176,144,208:2048" "176,144,208:512" "160,144,192:2048" "144,128,176:1024"; do
    crop=${cfg%%:*}; ws=${cfg##*:}; tag=$(echo $crop | tr , x)_ws$ws; sd=runs/smoke3080_$tag
    rm -rf $sd
    $PY f0_3080/ft_train.py $COMMON --crop $crop --cudnn-ws-mb $ws --out $sd --folds 0 --epochs 1 --limit 120 --max-steps 12 > logs/smoke3080_$tag.log 2>&1
    peak=$(grep -o '"peak_gib": [0-9.]*' $sd/log_fold0.jsonl 2>/dev/null | tail -1 | awk '{print $2}')
    spc=$(grep -o '"s_per_case": [0-9.]*' $sd/log_fold0.jsonl 2>/dev/null | tail -1 | awk '{print $2}')
    oom=$(grep -c "OutOfMemoryError" logs/smoke3080_$tag.log)
    log "smoke $tag: peak ${peak:-NA} GiB, s/case ${spc:-NA}, OOM lines $oom, done=$([ -f $sd/dev_fold0.csv ] && echo yes || echo no)"
    if [ "$oom" -eq 0 ] && [ -f $sd/dev_fold0.csv ] && [ -n "$peak" ] && awk "BEGIN{exit !($peak <= 8.8)}"; then CHOSEN=$cfg; break; fi
  done
  [ -z "$CHOSEN" ] && { log "no configuration fits the 3080 -> stop (report to coordinator)"; exit 1; }
  crop=${CHOSEN%%:*}; ws=${CHOSEN##*:}
  { echo; echo "## 修訂（$(date '+%Y-%m-%d %H:%M')，在正式訓練前、只依記憶體 smoke 決定，未看任何分數）"
    echo "- 硬體改為 CT-rate RTX 3080（10 GB），顯存上限 ${VRAM} GiB；快取直接讀 CT-rate Tony HDD 主副本。"
    echo "- crop = ${crop}（pilot 為 176,144,208）；cuDNN conv workspace 上限 ${ws} MiB（CUDNN_CONV_WSCAP_DBG）。其餘設定、判準、保存規則不變。"; } >> logs/full_fold0_protocol.md
  log "chosen crop $crop, cudnn ws cap $ws MiB -> start training (16 epochs, fold 0)"
  [ -f STOP_F0_3080 ] && { log "STOP_F0_3080"; exit 0; }
  nice -n 10 $PY f0_3080/ft_train.py $COMMON --crop $crop --cudnn-ws-mb $ws --out $OUT --folds 0 --epochs 16 > logs/full_ts_C_f0.log 2>&1 &
  P=$!; echo $P > logs/full_ts_C_f0.pid; log "ft_train pid $P"
  progress(){
    { echo "## $(date '+%m-%d %H:%M')"; echo
      echo "- ft_train pid $P alive: $([ -d /proc/$P ] && echo yes || echo no)"
      $PY - <<PYEOF 2>/dev/null
import json, datetime as dt
try: L = [json.loads(l) for l in open("$OUT/log_fold0.jsonl")]
except FileNotFoundError: L = []
print(f"- epochs done: {len(L)} / 16")
for r in L:
    print(f"- ep {r['ep']}: loss {r['loss']:.4f}, holdout macro {r['hold_macro']:.4f}, train {r['train_s']} s + eval {r['eval_s']} s, peak {r['peak_gib']} GiB")
if L:
    per = sum(r['train_s'] + r['eval_s'] for r in L) / len(L)
    eta = dt.datetime.now() + dt.timedelta(seconds=per * (16 - len(L)) + 2400)
    print(f"- mean epoch {per/60:.1f} min; ETA (incl. ~40 min OOF/dev scoring) {eta:%m-%d %H:%M}")
PYEOF
      echo; } >> logs/full_fold0_progress.md
  }
  echo "# 全量 TS297 微調 fold 0（3080）：進度（每 4 小時）" > logs/full_fold0_progress.md; echo >> logs/full_fold0_progress.md
  progress
  ( while [ -d /proc/$P ]; do sleep 14400; [ -d /proc/$P ] && progress; done ) &
  PG=$!
  wait $P; rc=$?; kill $PG 2>/dev/null; progress
  log "ft_train done rc=$rc $(grep -E 'fold 0 done' logs/full_ts_C_f0.log)"
fi
# ---- 2) evaluation (CPU), pre-registered criterion; never starts other folds
if [ -f $OUT/oof_fold0.csv ] && [ -f $OUT/dev_fold0.csv ]; then
  FT_ROOT=$O FT_SRC=$PWD/evalsrc FT_SPLIT=$O/split.csv nice -n 10 $PY ft_eval_fold0.py --run $OUT --out runs/eval_full_f0 --labels ft_labels_full.csv > logs/eval_full_f0.log 2>&1
  log "eval rc=$? $(grep -E '^\{' logs/eval_full_f0.log | tail -1)"
fi
touch FULL_F0_3080_DONE; log "FULL_F0_3080_DONE (report to coordinator; other folds are NOT started)"
