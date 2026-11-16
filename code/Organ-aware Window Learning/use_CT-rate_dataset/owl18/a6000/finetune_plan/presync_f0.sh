#!/bin/bash
# Incremental pre-sync of the fold-0 cache while the CT-rate build is still running (A6000 pulls; source = CT-rate Tony HDD
# ft_cache only, never CTDATA).  A case is taken only when its meta json (written last, atomically, by build_cache.py) is
# older than 2 min; per case C, MC, meta are pulled with rsync (temp file + rename; list order C < MC < meta, so the local
# meta also marks a complete case).  fit rows -> nvme ft_cache_full, holdout / fold-0 OOF / dev rows -> Passport.
# Stops by itself when DONE_traindev.json exists (the fold-0 driver pid 411690 then pulls whatever is left and starts training)
# or when nvme free < 27 GB (floor 25 GB).  Bandwidth (KB/s) is read from presync_bw.txt each batch.  stop: touch STOP_PRESYNC.
cd ~/Desktop/Tony/VLM/ctrate_owl18/finetune_plan || exit 1
CT=daikso@192.168.0.189; SRC=/media/daikso/Tony/CT-rate/owl18/ft_cache
NV=$HOME/Desktop/Tony/VLM/ctrate_owl18/ft_cache_full; PP=/media/advantech/Passport/Tony/ctrate_ft_cache_other
log(){ echo "$(date '+%m-%d %H:%M:%S') presync: $*" >> logs/driver_full_f0.log; }
[ -f presync_bw.txt ] || echo 60000 > presync_bw.txt
log "pid $$ start"
while true; do
  [ -f STOP_PRESYNC ] && { log "STOP_PRESYNC"; exit 0; }
  ssh -o BatchMode=yes $CT "test -f $SRC/logs/DONE_traindev.json" && { log "DONE_traindev.json present -> exit (driver pulls the rest)"; exit 0; }
  fr=$(df --output=avail -BG / | tail -1 | tr -dc 0-9)
  [ "$fr" -lt 27 ] && { log "nvme free ${fr}G < 27G -> exit"; exit 1; }
  ssh -o BatchMode=yes $CT "cd $SRC/meta && find . -name '*.json' -mmin +2 -printf '%f\n'" | sed 's/\.json$//' > presync_ready.txt
  ~/miniconda3/envs/radar/bin/python - <<EOF
import os
ready = set(l.strip() for l in open("presync_ready.txt") if l.strip())
for ids_f, dst, out in (("ids_fold0_fit.txt", "$NV", "presync_fit.txt"), ("ids_fold0_other.txt", "$PP", "presync_other.txt")):
    todo = [i for i in (l.strip() for l in open(ids_f)) if i and i in ready and not os.path.exists(f"{dst}/meta/{i}.json")][:400]
    with open(out, "w") as fh:
        for i in todo: fh.write(f"C/{i}.b2\nMC/{i}.b2\nmeta/{i}.json\n")
EOF
  nf=$(( $(wc -l < presync_fit.txt) / 3 )); no=$(( $(wc -l < presync_other.txt) / 3 )); bw=$(cat presync_bw.txt)
  if [ $nf -eq 0 ] && [ $no -eq 0 ]; then sleep 90; continue; fi
  t=$(date +%s)
  if [ $nf -gt 0 ]; then
    rsync -rt --bwlimit=$bw --files-from=presync_fit.txt $CT:$SRC/ $NV/ || log "rsync fit rc=$?"
    log "fit +$nf in $(( $(date +%s) - t )) s (bw ${bw} KB/s); nvme $(ls $NV/meta | wc -l)/15131, free $(df -h / | tail -1 | awk '{print $4}')"
  else
    rsync -rt --bwlimit=$bw --files-from=presync_other.txt $CT:$SRC/ $PP/ || log "rsync other rc=$?"
    log "other +$no in $(( $(date +%s) - t )) s (bw ${bw} KB/s); Passport $(ls $PP/meta | wc -l)/8737"
  fi
done
