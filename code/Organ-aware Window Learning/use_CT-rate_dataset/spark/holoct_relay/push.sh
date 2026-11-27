#!/bin/bash
set -o pipefail
LOG=~/Desktop/Tony/holoct_relay/push.log
echo "start $(date)" > $LOG
ssh nano5b "mkdir -p /work/u3254574/Tony/holoct" && \
ssh -o BatchMode=yes daikso@192.168.0.189 "tar -C /media/daikso/Tony/CT-rate/owl18/holoct_eval -cf - data_dev5mm" | \
  ssh nano5b "tar -C /work/u3254574/Tony/holoct -xf -" >> $LOG 2>&1
rc=$?
echo "rc=$rc end $(date)" >> $LOG
ssh nano5b "ls /work/u3254574/Tony/holoct/data_dev5mm/*.nii.gz | wc -l; du -sh /work/u3254574/Tony/holoct/data_dev5mm" >> $LOG 2>&1
touch ~/Desktop/Tony/holoct_relay/DONE
