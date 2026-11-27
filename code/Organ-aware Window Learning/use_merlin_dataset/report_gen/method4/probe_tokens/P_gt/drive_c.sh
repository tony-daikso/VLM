#!/bin/bash
# Spark: wait for the stage_c rsync, verify, wait for a free GPU, run the step-(c) forward, ship hs to CT-rate
W=~/Desktop/Tony/VLM/OWL/report_gen/m4/probe_tokens/P_gt
CT=daikso@192.168.0.189
R=/media/daikso/Tony/VLM/OWL/report_gen/m4/probe_tokens/P_gt
cd $W
log() { echo "[$(date +%H:%M:%S)] $*" >> logs/drive_c.log; }
while pgrep -f "rsync -a -e ssh -o BatchMode=yes $CT:$R/stage_c" >/dev/null; do sleep 30; done
L=$(du -sb stage_c | cut -f1); RS=$(ssh -o BatchMode=yes $CT "du -sb $R/stage_c" | cut -f1)
log "rsync done: local $L remote $RS"
[ "$L" = "$RS" ] || { log "size mismatch, re-rsync"; rsync -a -e "ssh -o BatchMode=yes" $CT:$R/stage_c/ stage_c/ >> logs/rsync_c.log 2>&1; }
while [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; do log "GPU busy, waiting"; sleep 60; done
log "start forward"; T0=$(date +%s)
bash code/run_c.sh $W/stage_c $W/hs_c full --batch 8
log "forward exit $(tail -1 logs/full.log) in $(( $(date +%s) - T0 )) s"
rsync -a -e "ssh -o BatchMode=yes" hs_c/ $CT:$R/hs_c/ && log "hs shipped" && touch logs/drive_c.done
