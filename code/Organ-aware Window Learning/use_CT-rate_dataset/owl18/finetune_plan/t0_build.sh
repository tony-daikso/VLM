#!/bin/bash
# T0 driver (CT-rate): wait until the nodule pilot has finished reading the HDD (DONE_pilot.json exists OR pid 1040587 gone;
# decided by file / pid only, no command-line matching), then build the fine-tune cache: pilot 3,500 ids first, then train+dev
# (23,868 ids; pilot ids are skipped as done).  Output /media/daikso/Tony/CT-rate/owl18/ft_cache (A, C, M3, MC, meta).
# HDD reads go through the shared flock /media/daikso/Tony/CT-rate/owl18/hdd.lock (build_cache.py).
# stop: touch finetune_plan/STOP_DRIVER (before / between stages) or touch ft_cache/STOP (workers stop after the current case).
cd /media/daikso/Tony/CT-rate/owl18/finetune_plan || exit 1
PY=/home/daikso/miniconda3/envs/radar/bin/python
NODONE=/media/daikso/Tony/CT-rate/owl18/nodule_feats/logs/DONE_pilot.json
OUT=/media/daikso/Tony/CT-rate/owl18/ft_cache
log(){ echo "$(date '+%m-%d %H:%M:%S') $*" >> logs/driver_cache.log; }
log "driver pid $$ start; waiting for T0"
while [ ! -f "$NODONE" ] && [ -d /proc/1040587 ]; do
  [ -f STOP_DRIVER ] && { log "STOP_DRIVER before T0"; exit 0; }
  sleep 30
done
log "T0: DONE_pilot.json=$([ -f "$NODONE" ] && echo yes || echo no) pid1040587_alive=$([ -d /proc/1040587 ] && echo yes || echo no)"
[ -f STOP_DRIVER ] && { log "STOP_DRIVER"; exit 0; }
nice -n 5 $PY build_cache.py --ids-file ids_pilot.txt --tag pilot --workers 6 > logs/build_pilot.log 2>&1
log "pilot build rc=$? $(tail -1 logs/build_pilot.log)"
[ -f $OUT/logs/DONE_pilot.json ] || { log "pilot not done -> stop"; exit 1; }
[ -f STOP_DRIVER ] && { log "STOP_DRIVER after pilot"; exit 0; }
nice -n 5 $PY build_cache.py --ids-file ids_traindev.txt --tag traindev --workers 6 > logs/build_traindev.log 2>&1
log "traindev build rc=$? $(tail -1 logs/build_traindev.log)"
