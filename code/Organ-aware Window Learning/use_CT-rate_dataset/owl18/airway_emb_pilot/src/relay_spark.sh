#!/bin/bash
# Mac relay: stream finished CT-rate stage/*.npz to nano5 stage/ via tar pipe (nothing stored on the Mac).
# Loops until CT-rate logs/DONE_prep.json exists and every staged file is on nano5. Verifies by size.
SRC=/home/daikso_spark/Desktop/Tony/airway_emb_pilot/stage
DST=/work/james128333/Tony/airway_emb_pilot/stage
LOG=/home/daikso_spark/Desktop/Tony/airway_emb_pilot/logs/relay.log
SCR=$(dirname "$0")/rs
while true; do
  if ! ssh -O check nano5 2>/dev/null; then echo "$(date) nano5 control socket gone -> stop" | ssh sparks "cat >> $LOG"; exit 3; fi
  done_flag=$(ssh sparks "test -f $SRC/../logs/DONE_prep.json && echo 1 || echo 0")
  ssh sparks "cd $SRC && find . -maxdepth 1 -name '*.npz' ! -name '*.tmp.npz' -printf '%f %s\n' | sort" > "$SCR/src.lst"
  ssh nano5 "cd $DST && find . -maxdepth 1 -name '*.npz' -printf '%f %s\n' | sort" > "$SCR/dst.lst"
  comm -23 "$SCR/src.lst" "$SCR/dst.lst" | awk '{print $1}' > "$SCR/todo.lst"
  n=$(wc -l < "$SCR/todo.lst" | tr -d ' ')
  if [ "$n" -gt 0 ]; then
    head -400 "$SCR/todo.lst" > "$SCR/batch.lst"
    t0=$(date +%s)
    ssh sparks "cd $SRC && tar cf - -T -" < "$SCR/batch.lst" | ssh nano5 "cd $DST && tar xf -"
    echo "$(date '+%F %T') sent $(wc -l < "$SCR/batch.lst" | tr -d ' ') files in $(( $(date +%s) - t0 )) s; todo before batch $n; prep_done=$done_flag" | ssh sparks "cat >> $LOG"
  else
    if [ "$done_flag" = "1" ]; then
      echo "$(date '+%F %T') ALL TRANSFERRED $(wc -l < "$SCR/dst.lst" | tr -d ' ') files" | ssh sparks "cat >> $LOG"
      ssh nano5 "touch $DST/../logs/TRANSFER_DONE_spark"
      rm -f "$SCR"/*.lst
      exit 0
    fi
    sleep 120
  fi
done
