#!/bin/bash
# d117_5mm_full (Spark): pull CT-rate crop5 packs to Spark crop5/ (decoupled from push_loop.sh so the push never waits on the LAN)
F=$HOME/Desktop/Tony/d117_5mm_full
CT=daikso@192.168.0.189:/media/daikso/Tony/CT-rate/owl18/d117_5mm_full
while true; do
  [ -e $F/STOP_push ] && break
  rsync -a --remove-source-files --exclude '*.tmp.npz' -e "ssh -o BatchMode=yes" "$CT/crop5/" $F/crop5/ 2>>$F/logs/pull_err.log
  if ssh -o BatchMode=yes daikso@192.168.0.189 "test -e /media/daikso/Tony/CT-rate/owl18/d117_5mm_full/logs/DONE_pack_ct.json && [ -z \"\$(ls /media/daikso/Tony/CT-rate/owl18/d117_5mm_full/crop5 | grep -v tmp)\" ]"; then echo "$(date '+%F %T') pull complete"; break; fi
  sleep 60
done
