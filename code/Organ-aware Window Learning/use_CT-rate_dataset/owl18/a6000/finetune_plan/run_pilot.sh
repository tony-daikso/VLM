#!/bin/bash
# Fine-tune pilot driver (A6000).  1) wait for the CT-rate pilot cache (ft_cache/logs/DONE_pilot.json)  2) pull the 3,500 pilot
# cases (A, C, M3, MC, meta) to ~/Desktop/Tony/VLM/ctrate_owl18/ft_cache_pilot  3) labels = ctfm/pilot/labels_pilot.csv rows with a
# cache entry  4) TS297 tf2 on C (main) and, when GPU memory allows, CT-FM tf2 on A in parallel (5-fold OOF on 3,000 + 500 dev)
# 5) ft_eval.py (gate).  GPU: waits for >= 16 GB free before TS (cap 12 GB) and >= 12 GB free before CT-FM (cap 8 GB).
# stop: touch STOP_DRIVER (driver) / runs/<run>/STOP (training, after the current epoch).
cd ~/Desktop/Tony/VLM/ctrate_owl18/finetune_plan || exit 1
R=~/miniconda3/envs/radar/bin/python; C=~/Desktop/Tony/VLM/ctrate_owl18/ctfm/venv/bin/python
CT=daikso@192.168.0.189; SRC=/media/daikso/Tony/CT-rate/owl18/ft_cache; DST=$HOME/Desktop/Tony/VLM/ctrate_owl18/ft_cache_pilot
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
log(){ echo "$(date '+%m-%d %H:%M:%S') $*" >> logs/driver_pilot.log; }
freemb(){ nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1; }
log "driver pid $$ start; waiting for $SRC/logs/DONE_pilot.json"
until ssh -o BatchMode=yes $CT "test -f $SRC/logs/DONE_pilot.json"; do
  [ -f STOP_DRIVER ] && { log "STOP_DRIVER"; exit 0; }
  sleep 60
done
log "pilot cache done: $(ssh $CT "cat $SRC/logs/DONE_pilot.json" | tr -d '\n ')"
mkdir -p $DST
t=$(date +%s)
ssh $CT "cd $SRC && python3 -c \"
import os
ids=[l.strip() for l in open('/media/daikso/Tony/CT-rate/owl18/finetune_plan/ids_pilot.txt') if l.strip()]
for i in ids:
    if os.path.exists(f'meta/{i}.json'):
        for k in ('A','C','M3','MC'): print(f'{k}/{i}.b2')
        print(f'meta/{i}.json')
\" | tar -cf - -T -" | tar -C $DST -xf -
log "pulled in $(( $(date +%s) - t )) s: $(ls $DST/meta | wc -l) cases, $(du -sh $DST | cut -f1)"
$R - <<EOF >> logs/driver_pilot.log 2>&1
import os, pandas as pd
lab = pd.read_csv(os.path.expanduser("~/Desktop/Tony/VLM/ctrate_owl18/ctfm/pilot/labels_pilot.csv"))
assert set(lab.split) <= {"train", "dev"}
ok = lab.volume.map(lambda v: os.path.exists(f"$DST/meta/{v}.json"))
lab[ok].to_csv("ft_labels_pilot.csv", index=False)
print("labels:", len(lab), "with cache:", int(ok.sum()), "missing:", lab.volume[~ok].tolist()[:20])
EOF
mkdir -p runs
until [ "$(freemb)" -ge 16000 ]; do log "waiting for GPU (free $(freemb) MiB)"; [ -f STOP_DRIVER ] && exit 0; sleep 120; done
log "start TS297 tf2 C (free $(freemb) MiB)"
nice -n 10 $R ft_train.py --arch ts --input C --labels ft_labels_pilot.csv --cache $DST --out runs/pilot_ts_C --vram-gb 12 --workers 4 > logs/pilot_ts_C.log 2>&1 &
P1=$!
sleep 600
if [ "$(freemb)" -ge 12000 ] && [ ! -f STOP_DRIVER ]; then
  log "start CT-FM tf2 A in parallel (free $(freemb) MiB)"
  nice -n 10 $C ft_train.py --arch ctfm --input A --labels ft_labels_pilot.csv --cache $DST --out runs/pilot_ctfm_A --vram-gb 8 --workers 3 > logs/pilot_ctfm_A.log 2>&1 &
  P2=$!
else
  log "not enough GPU memory for CT-FM in parallel (free $(freemb) MiB); will run after TS"; P2=""
fi
wait $P1; log "TS done rc=$? $(grep -E 'ALL FOLDS' logs/pilot_ts_C.log)"
if [ -z "$P2" ] && [ ! -f STOP_DRIVER ]; then
  until [ "$(freemb)" -ge 12000 ]; do sleep 120; done
  log "start CT-FM tf2 A (after TS)"
  nice -n 10 $C ft_train.py --arch ctfm --input A --labels ft_labels_pilot.csv --cache $DST --out runs/pilot_ctfm_A --vram-gb 8 --workers 4 > logs/pilot_ctfm_A.log 2>&1 &
  P2=$!
fi
EV="ts_C=runs/pilot_ts_C"
[ -f runs/pilot_ts_C/oof_train.csv ] && nice -n 10 $R ft_eval.py --out runs/eval_ts_C $EV > logs/eval_ts_C.log 2>&1 && log "eval ts_C done"
[ -n "$P2" ] && { wait $P2; log "CT-FM done rc=$? $(grep -E 'ALL FOLDS' logs/pilot_ctfm_A.log)"; }
if [ -f runs/pilot_ctfm_A/oof_train.csv ] && [ -f runs/pilot_ts_C/oof_train.csv ]; then
  nice -n 10 $R ft_eval.py --out runs/eval_all $EV ctfm_A=runs/pilot_ctfm_A > logs/eval_all.log 2>&1 && log "eval all done"
fi
touch PILOT_DONE; log "PILOT_DONE"
