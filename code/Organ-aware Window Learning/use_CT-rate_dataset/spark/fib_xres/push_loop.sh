#!/bin/bash
# Spark: repeat push_to_nano5b.sh every 20 min while CT-rate thin patch extraction runs; one final push after "patches end".
cd $HOME/Desktop/Tony/fib_xres
CT="ssh -o BatchMode=yes daikso@192.168.0.189"
while true; do
  DONE=$($CT "grep -c 'patches end' /media/daikso/Tony/CT-rate/owl18/fib_xres/model/logs/chain.log" 2>/dev/null)
  echo "$(date '+%F %T') push start (extraction done flag=$DONE)" >> push_loop.log
  bash push_to_nano5b.sh >> push_loop.log 2>&1; echo "$(date '+%F %T') push rc=$?" >> push_loop.log
  [ "$DONE" = "1" ] && { echo "final push done" >> push_loop.log; break; }
  [ -f STOP_push ] && break
  sleep 1200
done
