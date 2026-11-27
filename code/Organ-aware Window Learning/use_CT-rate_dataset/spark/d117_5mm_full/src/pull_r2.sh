#!/bin/bash
# round 2: pull CT-rate r2/crop5 packs (alphabetical = round-2 list order) -> Spark r2/crop5; stream k of n (NR%n==k of the sorted
# listing, 100 per batch, --remove-source-files).  Ends when r2/PUSH_FINAL exists and the CT-rate dir has no finished packs.
F=$HOME/Desktop/Tony/d117_5mm_full; K=$1; NS=$2
CTH=daikso@192.168.0.189; CTD=/media/daikso/Tony/CT-rate/owl18/d117_5mm_full/r2/crop5
mkdir -p $F/r2/crop5
while true; do
  [ -e $F/r2/STOP_push_r2 ] && break
  ssh -o BatchMode=yes $CTH "ls $CTD | grep -v tmp | sort" | awk -v k=$K -v n=$NS 'NR%n==k' | head -100 > $F/r2/logs/pull_r2_$K.txt
  if [ -s $F/r2/logs/pull_r2_$K.txt ]; then
    rsync -a --remove-source-files --files-from=$F/r2/logs/pull_r2_$K.txt -e "ssh -o BatchMode=yes" $CTH:$CTD/ $F/r2/crop5/ 2>>$F/r2/logs/pull_r2_err.log
  else
    [ -e $F/r2/PUSH_FINAL ] && break
    sleep 30
  fi
done
echo "$(date '+%F %T') pull_r2 $K done"
