#!/bin/bash
D=/media/daikso/Tony/CT-rate/owl18/holoct_eval
cd $D/push
echo "start $(date)" > push_rev.log
rsync -a --ignore-existing --files-from=meta_list.txt $D/data_dev5mm/ nano5b:/work/u3254574/Tony/holoct/data_dev5mm/ >> push_rev.log 2>&1
rm -f chunk_*; split -l 40 -d -a 3 rev_list.txt chunk_
for c in chunk_*; do
  rsync -a --ignore-existing --files-from=$c $D/data_dev5mm/ nano5b:/work/u3254574/Tony/holoct/data_dev5mm/ >> push_rev.log 2>&1
  echo "$c done $(date +%T)" >> push_rev.log
  [ -f STOP_rev ] && break
done
echo "end $(date)" >> push_rev.log
touch DONE_rev
