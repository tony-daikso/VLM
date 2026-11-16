#!/bin/bash
# Full-data TS297 tf2 fine-tune, fold 0 only (A6000).  Protocol: logs/full_fold0_protocol.md.
# 1) wait for the CT-rate train+dev cache (ft_cache/logs/DONE_traindev.json; if the CT-rate cache driver pid 1066363 is gone
#    without that file -> stop)  2) placement: fold-0 fit rows -> nvme ft_cache_full (pilot files moved, the rest pulled);
#    holdout + fold-0 OOF + dev rows -> Passport ctrate_ft_cache_other; then the pilot cache dir is removed (pilot weights /
#    logits live in finetune_plan/runs and are kept)  3) GPU >= 16 GB free  4) ft_train.py 16 epochs, fold 0
#    5) ft_eval_fold0.py.  Progress every 4 h -> logs/full_fold0_progress.md.  stop: touch STOP_F0 (driver) / runs/full_ts_C_f0/STOP.
cd ~/Desktop/Tony/VLM/ctrate_owl18/finetune_plan || exit 1
R=~/miniconda3/envs/radar/bin/python
CT=daikso@192.168.0.189; SRC=/media/daikso/Tony/CT-rate/owl18/ft_cache
PIL=$HOME/Desktop/Tony/VLM/ctrate_owl18/ft_cache_pilot; NV=$HOME/Desktop/Tony/VLM/ctrate_owl18/ft_cache_full
PP=/media/advantech/Passport/Tony/ctrate_ft_cache_other; OUT=runs/full_ts_C_f0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
log(){ echo "$(date '+%m-%d %H:%M:%S') $*" >> logs/driver_full_f0.log; }
freemb(){ nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1; }
log "driver pid $$ start; waiting for $SRC/logs/DONE_traindev.json"
until ssh -o BatchMode=yes $CT "test -f $SRC/logs/DONE_traindev.json"; do
  [ -f STOP_F0 ] && { log "STOP_F0"; exit 0; }
  if ! ssh -o BatchMode=yes $CT "test -d /proc/1066363"; then
    sleep 20; ssh $CT "test -f $SRC/logs/DONE_traindev.json" && break
    log "CT-rate cache driver 1066363 ended without DONE_traindev.json -> stop"; exit 1
  fi
  sleep 120
done
log "train+dev cache done: $(ssh $CT "cat $SRC/logs/DONE_traindev.json" | tr -d '\n ')"
mkdir -p $NV/C $NV/MC $NV/meta $PP/C $PP/MC $PP/meta
# move pilot files of fit rows to the nvme full cache (same filesystem), copy pilot files of other rows to Passport
$R - <<EOF >> logs/driver_full_f0.log 2>&1
import os, shutil
fit = [l.strip() for l in open("ids_fold0_fit.txt") if l.strip()]; oth = [l.strip() for l in open("ids_fold0_other.txt") if l.strip()]
mv = cp = 0
for ids, dst, op in ((fit, "$NV", "mv"), (oth, "$PP", "cp")):
    for i in ids:
        if os.path.exists(f"$PIL/meta/{i}.json"):
            for k, e in (("C", "b2"), ("MC", "b2"), ("meta", "json")):
                s, d = f"$PIL/{k}/{i}.{e}", f"{dst}/{k}/{i}.{e}"
                if op == "mv": shutil.move(s, d)
                else: shutil.copyfile(s, d)
            if op == "mv": mv += 1
            else: cp += 1
print("pilot files reused: moved", mv, "copied", cp)
for ids, dst, nm in ((fit, "$NV", "missing_fit.txt"), (oth, "$PP", "missing_other.txt")):
    miss = [i for i in ids if not os.path.exists(f"{dst}/meta/{i}.json")]
    with open(nm, "w") as fh:
        for i in miss: fh.write(f"C/{i}.b2\nMC/{i}.b2\nmeta/{i}.json\n")
    print(nm, len(miss), "cases to pull")
EOF
rm -rf "$PIL"; log "removed pilot cache dir $PIL; nvme free $(df -h / | tail -1 | awk '{print $4}')"
t=$(date +%s); ssh $CT "cd $SRC && tar -cf - -T -" < missing_fit.txt | tar -C $NV -xf -; log "pulled fit rows to nvme in $(( $(date +%s) - t )) s"
t=$(date +%s); ssh $CT "cd $SRC && tar -cf - -T -" < missing_other.txt | tar -C $PP -xf -; log "pulled other rows to Passport in $(( $(date +%s) - t )) s"
log "cache: nvme $(ls $NV/meta | wc -l) cases $(du -sh $NV | cut -f1), Passport $(ls $PP/meta | wc -l) cases $(du -sh $PP | cut -f1); nvme free $(df -h / | tail -1 | awk '{print $4}')"
[ -f STOP_F0 ] && { log "STOP_F0"; exit 0; }
until [ "$(freemb)" -ge 16000 ]; do log "waiting for GPU (free $(freemb) MiB)"; [ -f STOP_F0 ] && exit 0; sleep 120; done
log "start ft_train fold 0, 16 epochs (GPU free $(freemb) MiB)"
nice -n 10 $R ft_train.py --arch ts --input C --labels ft_labels_full.csv --cache $NV,$PP --out $OUT --folds 0 --epochs 16 --vram-gb 12 --workers 4 > logs/full_ts_C_f0.log 2>&1 &
P=$!; echo $P > logs/full_ts_C_f0.pid; log "ft_train pid $P"
progress(){
  { echo "## $(date '+%m-%d %H:%M')"; echo
    n=$(grep -c '"ep"' $OUT/log_fold0.jsonl 2>/dev/null); n=${n:-0}
    echo "- epochs done: $n / 16; ft_train pid $P alive: $([ -d /proc/$P ] && echo yes || echo no)"
    $R - <<PYEOF 2>/dev/null
import json, datetime as dt
try:
    L = [json.loads(l) for l in open("$OUT/log_fold0.jsonl")]
except FileNotFoundError:
    L = []
for r in L:
    print(f"- ep {r['ep']}: loss {r['loss']:.4f}, holdout macro {r['hold_macro']:.4f}, train {r['train_s']} s + eval {r['eval_s']} s, peak {r['peak_gib']} GiB")
if L:
    per = sum(r['train_s'] + r['eval_s'] for r in L) / len(L)
    eta = dt.datetime.now() + dt.timedelta(seconds=per * (16 - len(L)) + 1200)
    print(f"- mean epoch {per/60:.1f} min; ETA (incl. ~20 min OOF/dev scoring) {eta:%m-%d %H:%M}")
PYEOF
    echo; } >> logs/full_fold0_progress.md
}
echo "# 全量 TS297 微調 fold 0：進度（每 4 小時）" > logs/full_fold0_progress.md; echo >> logs/full_fold0_progress.md
progress
( while [ -d /proc/$P ]; do sleep 14400; [ -d /proc/$P ] && progress; done ) &
PG=$!
wait $P; rc=$?
kill $PG 2>/dev/null
progress; log "ft_train done rc=$rc $(grep -E 'fold 0 done' logs/full_ts_C_f0.log)"
if [ -f $OUT/oof_fold0.csv ] && [ -f $OUT/dev_fold0.csv ]; then
  nice -n 10 $R ft_eval_fold0.py --run $OUT --out runs/eval_full_f0 > logs/eval_full_f0.log 2>&1
  log "eval rc=$? $(tail -2 logs/eval_full_f0.log | head -1)"
fi
touch FULL_F0_DONE; log "FULL_F0_DONE"
