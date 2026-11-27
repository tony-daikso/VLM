#!/bin/bash
# pbt_wall seg, nano5 share — Mac relay (nothing is stored on the Mac; tar pipes only; small list files in this dir).
#  1) ship finished CT-rate crops of lists/nano5.txt (crop_tail_log.csv ok rows) -> nano5 crops/  (staging capped at CAP crops)
#  2) pull nano5 out/ crop-grid masks -> CT-rate seg/nano5_back/, run paste_back.py, then delete those crops/out on nano5
#  3) submit seg_job.sbatch (1 GPU) when >= BURST crops are pending (or the producer is done), no pbtseg job exists and the
#     user has at most 1 running job (never take both nano5 slots)
# Stops when everything is pasted, when the nano5 ControlMaster is gone (exit 3), or on CT-rate seg/STOP_relay.
CT=/media/daikso/Tony/CT-rate/owl18/pbt_wall
NW=/work/james128333/Tony/pbt_wall
LOG=$CT/seg/logs/relay_nano5.log
SCR=$(cd "$(dirname "$0")" && pwd)
CAP=${CAP:-3000}; BURST=${BURST:-2000}; NOPROG=0; SUBMITTED=0; PULLED=0
say() { echo "$(date '+%F %T') $*" | ssh CT-rate "cat >> $LOG"; }
say "relay start CAP=$CAP BURST=$BURST"
while true; do
  if ! ssh -O check nano5 2>/dev/null; then say "nano5 ControlMaster gone -> stop (user must log in again)"; exit 3; fi
  if ssh CT-rate "test -f $CT/seg/STOP_relay"; then say "STOP_relay -> exit"; exit 0; fi
  # ---- 2) pull back finished masks
  ssh nano5 "cd $NW/out && ls | grep '^train_.*\.nii\.gz$'" > "$SCR/back.lst" 2>/dev/null
  nb=$(wc -l < "$SCR/back.lst" | tr -d ' ')
  if [ "$nb" -gt 0 ]; then
    ssh nano5 "cd $NW/out && tar cf - -T -" < "$SCR/back.lst" | ssh CT-rate "mkdir -p $CT/seg/nano5_back && cd $CT/seg/nano5_back && tar xf -"
    if [ "${PIPESTATUS[0]}${PIPESTATUS[1]}" = "00" ]; then
      ssh CT-rate "cd $CT/seg && source ~/miniconda3/etc/profile.d/conda.sh && conda activate radar && python src/paste_back.py >> logs/paste.log 2>&1"
      # delete on nano5 only what is now a full-grid mask on CT-rate
      ssh CT-rate "cd $CT/masks/lv117 && while read f; do [ -f \"\$f\" ] && echo \"\$f\"; done" < "$SCR/back.lst" > "$SCR/pasted.lst"
      np_=$(wc -l < "$SCR/pasted.lst" | tr -d ' ')
      ssh nano5 "cd $NW && while read f; do rm -f crops/\$f out/\$f; done" < "$SCR/pasted.lst"
      PULLED=$((PULLED + np_))
      say "pulled $nb masks, pasted+cleaned $np_"
    else
      say "pull failed (PIPESTATUS ${PIPESTATUS[*]})"
    fi
  fi
  # ---- 1) ship crops
  staged=$(ssh nano5 "ls $NW/crops | grep -c '^train_'")
  ssh CT-rate "cd $CT/seg/logs && touch relay_shipped.txt && awk -F, '\$3==\"ok\"{print \$2\".nii.gz\"}' crop_tail_log.csv 2>/dev/null | sort > /tmp/pbt_ok.$$ && sort relay_shipped.txt | comm -23 /tmp/pbt_ok.$$ - ; rm -f /tmp/pbt_ok.$$" > "$SCR/ship_all.lst"
  room=$(( CAP - staged )); [ $room -gt 300 ] && room=300
  ns=0
  if [ $room -gt 0 ] && [ -s "$SCR/ship_all.lst" ]; then
    head -n $room "$SCR/ship_all.lst" > "$SCR/ship.lst"
    ns=$(wc -l < "$SCR/ship.lst" | tr -d ' ')
    t0=$(date +%s)
    ssh CT-rate "cd $CT/masks/crop_int16 && tar cf - -T -" < "$SCR/ship.lst" | ssh nano5 "cd $NW/crops && tar xf -"
    if [ "${PIPESTATUS[0]}${PIPESTATUS[1]}" = "00" ]; then
      ssh CT-rate "cat >> $CT/seg/logs/relay_shipped.txt" < "$SCR/ship.lst"
      say "shipped $ns crops in $(( $(date +%s) - t0 )) s (staged before: $staged)"
    else
      say "ship failed (PIPESTATUS ${PIPESTATUS[*]})"; ns=0
    fi
  fi
  # ---- 3) burst job
  prod_done=$(ssh CT-rate "test -f $CT/seg/logs/DONE_crop_tail.json && echo 1 || echo 0")
  left_ship=$(( $(wc -l < "$SCR/ship_all.lst" | tr -d ' ') - ns ))
  read ncrop nout <<< "$(ssh nano5 "echo \$(ls $NW/crops | grep -c '^train_') \$(ls $NW/out | grep -c '^train_')")"
  pend=$(( ncrop - nout ))
  myjob=$(ssh nano5 "squeue -u \$USER -n pbtseg -h | wc -l")
  nrun=$(ssh nano5 "squeue -u \$USER -t R -h | wc -l")
  if [ "$myjob" -eq 0 ]; then
    if [ $SUBMITTED -eq 1 ]; then   # the last burst has ended
      if [ $((PULLED + nout)) -eq 0 ]; then NOPROG=$((NOPROG+1)); else NOPROG=0; fi
      SUBMITTED=0
    fi
    if [ $NOPROG -ge 2 ]; then say "two bursts without progress (pending $pend) -> stop; leftover crops on nano5 need the 3080"; exit 4; fi
    if [ $pend -gt 0 ] && { [ $pend -ge $BURST ] || [ "$prod_done$left_ship" = "10" ]; }; then
      if [ "$nrun" -le 1 ]; then
        jid=$(ssh nano5 "sbatch --parsable $NW/src/seg_job.sbatch")
        SUBMITTED=1; PULLED=0
        say "submitted burst job $jid for $pend pending crops (user running jobs before: $nrun)"
      else
        say "burst due ($pend pending) but user already has $nrun running jobs -> wait"
      fi
    fi
    if [ "$prod_done" = "1" ] && [ "$left_ship" -le 0 ] && [ "$ncrop" -eq 0 ] && [ "$nout" -eq 0 ]; then
      ssh CT-rate "echo '{\"finished\": \"$(date '+%F %T')\"}' > $CT/seg/logs/NANO5_SHARE_DONE.json"
      say "ALL DONE: nano5 share shipped, segmented, pasted"
      rm -f "$SCR"/*.lst; exit 0
    fi
  fi
  [ $ns -ge 300 ] || sleep 300
done
