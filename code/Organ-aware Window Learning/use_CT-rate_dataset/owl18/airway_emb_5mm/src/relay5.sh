#!/bin/bash
# Mac relay: <host>:<root>/{stagethin,stage5} -> nano5 (tar pipe into incoming_<dir>/, then atomic mv; nothing stored on the Mac).
# usage: relay5.sh sparks /home/daikso_spark/Desktop/Tony/airway_emb_5mm spark
#        relay5.sh CT-rate /media/daikso/Tony/CT-rate/owl18/airway_emb_5mm ct
# Loops until <root>/logs/DONE_prep5.json exists and every staged file is on nano5; then touches nano5 logs/TRANSFER_DONE_<tag>,
# and logs/TRANSFER_DONE once both TRANSFER_DONE_spark and TRANSFER_DONE_ct exist.
H=$1; SRC=$2; TAG=$3
DST=/work/james128333/Tony/airway_emb_5mm
LOG=$SRC/logs/relay5.log
SCR=$(dirname "$0")/rs5_$TAG
mkdir -p "$SCR"
while true; do
  if ! ssh -O check nano5 2>/dev/null; then echo "$(date) nano5 control socket gone -> stop" | ssh $H "cat >> $LOG"; exit 3; fi
  done_flag=$(ssh $H "test -f $SRC/logs/DONE_prep5.json && echo 1 || echo 0")
  sent=0
  for d in stagethin stage5; do
    ssh $H "test -d $SRC/$d && cd $SRC/$d && find . -maxdepth 1 -name '*.npz' ! -name '*.tmp.npz' -printf '%f\n' | sort" > "$SCR/src.lst"
    ssh nano5 "cd $DST/$d && find . -maxdepth 1 -name '*.npz' -printf '%f\n' | sort" > "$SCR/dst.lst"
    comm -23 "$SCR/src.lst" "$SCR/dst.lst" > "$SCR/todo.lst"
    n=$(wc -l < "$SCR/todo.lst" | tr -d ' ')
    if [ "$n" -gt 0 ]; then
      head -150 "$SCR/todo.lst" > "$SCR/batch.lst"
      t0=$(date +%s)
      ssh $H "cd $SRC/$d && tar cf - -T -" < "$SCR/batch.lst" | ssh nano5 "mkdir -p $DST/incoming_${TAG}_$d && cd $DST/incoming_${TAG}_$d && tar xf - && find . -maxdepth 1 -name '*.npz' -exec mv -t $DST/$d/ {} +"
      echo "$(date '+%F %T') $d sent $(wc -l < "$SCR/batch.lst" | tr -d ' ') files in $(( $(date +%s) - t0 )) s; todo before batch $n; prep_done=$done_flag" | ssh $H "cat >> $LOG"
      sent=1
    fi
  done
  if [ "$sent" = 0 ]; then
    if [ "$done_flag" = "1" ]; then
      echo "$(date '+%F %T') ALL TRANSFERRED ($TAG)" | ssh $H "cat >> $LOG"
      ssh nano5 "touch $DST/logs/TRANSFER_DONE_$TAG; cd $DST/logs && test -f TRANSFER_DONE_spark && test -f TRANSFER_DONE_ct && touch TRANSFER_DONE"
      rm -f "$SCR"/*.lst
      exit 0
    fi
    sleep 60
  fi
done
