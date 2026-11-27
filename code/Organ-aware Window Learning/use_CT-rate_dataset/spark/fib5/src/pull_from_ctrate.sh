#!/bin/bash
# pull CT-rate-extracted patches/meta to Spark NVMe as they appear (fresh files come from the CT-rate page cache)
D=$HOME/Desktop/Tony/fib5; C=daikso@192.168.0.189:/media/daikso/Tony/CT-rate/owl18/fib5
while true; do
  fin=0; ssh -o BatchMode=yes daikso@192.168.0.189 test -e /media/daikso/Tony/CT-rate/owl18/fib5/logs/CTRATE_ALL_DONE && fin=1
  rsync -a --ignore-existing --exclude "*.tmp.*" $C/work/patches/ $D/work/patches/
  rsync -a --ignore-existing --exclude "*.tmp.*" $C/work/meta/ $D/work/meta/
  [ $fin = 1 ] && break
  sleep 120
done
echo PULL_DONE $(date) >> $D/logs/pull_from_ctrate.log
