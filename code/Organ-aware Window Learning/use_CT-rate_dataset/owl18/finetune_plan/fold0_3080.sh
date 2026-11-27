#!/bin/bash
# Full-data TS297 tf2 fine-tune, fold 0 only, on the CT-rate RTX 3080 (10 GB).  Protocol unchanged (logs/full_fold0_protocol.md):
# 16 epochs, bs 1 x accum 8, bf16, inner holdout 12 % (rng 5), per-epoch holdout scores + logits, best weights, fold-0 OOF + dev logits;
# criterion evaluated by ft_eval_fold0.py on fold-0 OOF rows only; no other fold is started.
# Data: CT-rate master cache /media/daikso/Tony/CT-rate/owl18/ft_cache (Tony ext4 HDD; never CTDATA, so no hdd.lock needed).
# Waits (file / pid only, no command-line matching):
#   a) ft_cache/logs/DONE_traindev.json   b) nodule_feats/logs/DONE_full.json exists AND the pid in nodule_feats/logs/full.pid is gone
#   c) 3080 idle: memory.used < 800 MiB and no compute process.   (probe_full.py is CPU-based and may run alongside.)
# Memory (3080 = 10 GB, pilot peak 9.35 GB): cudnn.benchmark off (ft_train default), cuDNN conv workspace capped
# (CUDNN_CONV_WSCAP_DBG=1024 MiB), expandable segments, activation checkpointing of the trained stages (ft_train default),
# cap 9.3 GiB; a 1-epoch preflight on the 20 smoke cases picks the largest crop that runs without OOM:
#   176x144x208 (pilot) -> 160x144x192 -> 144x128x176.
# stop: touch STOP_F0_3080 (before training) / runs/full_ts_C_f0/STOP (after the current epoch).
cd /media/daikso/Tony/CT-rate/owl18/finetune_plan || exit 1
PY=/home/daikso/miniconda3/envs/radar/bin/python
OWL=/media/daikso/Tony/CT-rate/owl18; CACHE=$OWL/ft_cache; NOD=$OWL/nodule_feats/logs; OUT=runs/full_ts_C_f0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDNN_CONV_WSCAP_DBG=1024
export FT_ROOT=$OWL FT_SRC=$OWL/finetune_plan/evalsrc FT_SPLIT=$OWL/split.csv
COMMON="--arch ts --input C --encoder-src $OWL/src --vram-gb 9.3 --workers 4"
log(){ echo "$(date '+%m-%d %H:%M:%S') $*" >> logs/driver_f0_3080.log; }
used(){ nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1; }
napps(){ nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -c . ; }
log "driver pid $$ start"
until [ -f $CACHE/logs/DONE_traindev.json ]; do [ -f STOP_F0_3080 ] && exit 0; log "waiting: cache DONE_traindev.json"; sleep 600; done
while true; do
  [ -f STOP_F0_3080 ] && { log "STOP_F0_3080"; exit 0; }
  ep=$(cat $NOD/full.pid 2>/dev/null)
  if [ -f $NOD/DONE_full.json ] && { [ -z "$ep" ] || [ ! -d /proc/$ep ]; }; then break; fi
  sleep 600
done
log "extraction finished: DONE_full.json present, pid ${ep:-?} gone"
until [ "$(used)" -lt 800 ] && [ "$(napps)" -eq 0 ]; do [ -f STOP_F0_3080 ] && exit 0; log "waiting: 3080 busy (used $(used) MiB, apps $(napps))"; sleep 300; done
log "3080 idle (used $(used) MiB)"
CROP=""
for c in 176,144,208 160,144,192 144,128,176; do
  rm -rf runs/preflight_$c
  nice -n 10 $PY ft_train.py $COMMON --labels preflight_labels.csv --cache smoke_cache --out runs/preflight_$c --folds 0 --epochs 1 --crop $c > logs/preflight_$c.log 2>&1
  if grep -q "fold 0 done" logs/preflight_$c.log && ! grep -q "OutOfMemoryError" logs/preflight_$c.log; then
    CROP=$c; log "preflight ok crop $c: $(grep -o '"peak_gib": [0-9.]*' logs/preflight_$c.log | head -1), $(grep -o '"s_per_case": [0-9.]*' logs/preflight_$c.log | head -1)"; break
  fi
  log "preflight crop $c failed: $(grep -m1 -oE 'OutOfMemoryError|[A-Za-z]+Error' logs/preflight_$c.log)"
done
[ -z "$CROP" ] && { log "no crop fits on the 3080 -> stop (report to coordinator)"; exit 1; }
log "start ft_train fold 0, 16 epochs, crop $CROP"
nice -n 10 $PY ft_train.py $COMMON --labels ft_labels_full.csv --cache $CACHE --out $OUT --folds 0 --epochs 16 --crop $CROP > logs/full_ts_C_f0.log 2>&1 &
P=$!; echo $P > logs/full_ts_C_f0.pid; log "ft_train pid $P"
progress(){
  { echo "## $(date '+%m-%d %H:%M')  (3080, crop $CROP)"; echo
    echo "- ft_train pid $P alive: $([ -d /proc/$P ] && echo yes || echo no)"
    $PY - <<PYEOF 2>/dev/null
import json, datetime as dt
try:
    L = [json.loads(l) for l in open("$OUT/log_fold0.jsonl")]
except FileNotFoundError:
    L = []
print(f"- epochs done: {len(L)} / 16")
for r in L:
    print(f"- ep {r['ep']}: loss {r['loss']:.4f}, holdout macro {r['hold_macro']:.4f}, train {r['train_s']} s + eval {r['eval_s']} s, peak {r['peak_gib']} GiB")
if L:
    per = sum(r['train_s'] + r['eval_s'] for r in L) / len(L)
    eta = dt.datetime.now() + dt.timedelta(seconds=per * (16 - len(L)) + 1800)
    print(f"- mean epoch {per/60:.1f} min; ETA (incl. ~30 min OOF/dev scoring) {eta:%m-%d %H:%M}")
PYEOF
    echo; } >> logs/full_fold0_progress.md
}
echo "# 全量 TS297 微調 fold 0（3080）：進度（每 4 小時）" > logs/full_fold0_progress.md; echo >> logs/full_fold0_progress.md
progress
( while [ -d /proc/$P ]; do sleep 14400; [ -d /proc/$P ] && progress; done ) &
PG=$!
wait $P; rc=$?
kill $PG 2>/dev/null
progress; log "ft_train done rc=$rc $(grep -E 'fold 0 done' logs/full_ts_C_f0.log)"
if [ -f $OUT/oof_fold0.csv ] && [ -f $OUT/dev_fold0.csv ]; then
  nice -n 10 $PY ft_eval_fold0.py --run $OUT --out runs/eval_full_f0 > logs/eval_full_f0.log 2>&1
  log "eval rc=$? $(grep -E '^\{' logs/eval_full_f0.log | tail -1)"
fi
touch FULL_F0_DONE; log "FULL_F0_DONE"
