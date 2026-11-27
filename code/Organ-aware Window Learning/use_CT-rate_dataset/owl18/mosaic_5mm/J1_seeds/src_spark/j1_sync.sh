#!/bin/bash
# after each seed final.done: md5 of fold0-4.pt + final.pt + configs -> runs/weights_md5.txt, then rsync runs/<cfg>, logs, src to CT-rate (hdd.lock flock).
J=~/Desktop/Tony/mosaic_5mm/J1_seeds; CT=daikso@192.168.0.189; DST=/media/daikso/Tony/CT-rate/owl18/mosaic_5mm/J1_seeds
cd $J
for S in 3 4 5; do
  C=fV1s$S
  while [ ! -f runs/$C/final.done ]; do [ -f logs/STOP_queue ] && exit 0; grep -q "rc=[1-9]" logs/queue.log && exit 1; sleep 60; done
  (cd runs && md5sum $C/fold0.pt $C/fold1.pt $C/fold2.pt $C/fold3.pt $C/fold4.pt $C/final.pt $C/config_cv.json $C/config_final.json) >> runs/weights_md5.txt
  nice -n 10 rsync -a --rsync-path="flock /media/daikso/Tony/CT-rate/owl18/hdd.lock rsync" runs/$C runs/weights_md5.txt $CT:$DST/runs/
  nice -n 10 rsync -a --rsync-path="flock /media/daikso/Tony/CT-rate/owl18/hdd.lock rsync" logs/ $CT:$DST/logs/
  rsync -a --rsync-path="flock /media/daikso/Tony/CT-rate/owl18/hdd.lock rsync" src/ $CT:$DST/src_spark/
  ssh $CT "cd $DST/runs && md5sum -c --quiet <(grep \" $C/\" weights_md5.txt) && echo $C ct_md5_ok" >> logs/sync.log 2>&1
  echo "$(date +%F_%T) synced $C" >> logs/sync.log
done
echo "$(date +%F_%T) sync all done" >> logs/sync.log
