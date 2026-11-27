#!/bin/bash
# Spark: pull the pilot compact stage files prepared on CT-rate (local CTDATA read, d117_prep --source local) into Spark stage_c
# (LAN, small files); the push daemon then forwards them to nano5. Ends after ctprep DONE_prep_pilot_ct.json + final pass.
R=$HOME/Desktop/Tony/d117_5mm_ft
C=daikso@192.168.0.189:/media/daikso/Tony/CT-rate/owl18/d117_5mm_ft/ctprep
while :; do
  [ -f $R/STOP ] && break
  fin=$(ssh -o BatchMode=yes daikso@192.168.0.189 "ls /media/daikso/Tony/CT-rate/owl18/d117_5mm_ft/ctprep/logs/DONE_prep_pilot_ct.json 2>/dev/null | wc -l")
  rsync -a --exclude='*.tmp.npz' -e "ssh -o BatchMode=yes" $C/stage_c/ $R/stage_c/ && echo "[$(date '+%F %T')] pulled; spark stage_c $(ls $R/stage_c | wc -l)"
  [ "$fin" = 1 ] && { echo DONE; break; }
  sleep 120
done
