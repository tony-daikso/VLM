#!/bin/bash
# extra pull streams for round-1 CT-rate crop5 packs (disjoint tail-first file lists; pull_loop.sh keeps doing the head)
# usage: pull_extra.sh <k> <nstreams>   stream k takes every n-th file of the reversed listing
F=$HOME/Desktop/Tony/d117_5mm_full; K=$1; NS=$2
CTH=daikso@192.168.0.189; CTD=/media/daikso/Tony/CT-rate/owl18/d117_5mm_full/crop5
while true; do
  [ -e $F/STOP_push ] || [ -e $F/STOP_pull_extra ] && break
  ssh -o BatchMode=yes $CTH "ls $CTD | grep -v tmp | sort -r" | awk -v k=$K -v n=$NS 'NR%n==k' | head -100 > $F/logs/pull_extra_$K.txt
  [ -s $F/logs/pull_extra_$K.txt ] || break
  rsync -a --remove-source-files --files-from=$F/logs/pull_extra_$K.txt -e "ssh -o BatchMode=yes" $CTH:$CTD/ $F/crop5/ 2>>$F/logs/pull_extra_err.log
done
echo "$(date '+%F %T') pull_extra $K done"
