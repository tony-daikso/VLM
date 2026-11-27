#!/bin/bash
# d117_5mm_full round 2 (Spark): pull CT-rate r2/crop5 -> Spark r2/crop5, push Spark r2/crop5 -> nano5 crop5/ (cm-nano5b2, 2 streams,
# retry with backoff), log pushed ids, delete local copies.  Starts after the round-1 push loop wrote TRANSFER_DONE (no bandwidth
# competition) [v2 19:10: no wait; the CT-rate pull is done by pull_r2.sh (3 streams)].  Ends when r2/PUSH_FINAL exists (list decided, all packs made) and both r2/crop5 dirs are empty.  STOP: r2/STOP_push_r2
F=$HOME/Desktop/Tony/d117_5mm_full; X=$F/r2
CTH=daikso@192.168.0.189; CTX=/media/daikso/Tony/CT-rate/owl18/d117_5mm_full/r2
N="ssh -o BatchMode=yes -o ControlPath=$HOME/.ssh/cm-nano5b2 -o ServerAliveInterval=30"
R=/work/u3254574/Tony/d117_5mm_full
mkdir -p $X/crop5 $X/logs; P=$X/logs/pushed_r2.txt; touch $P
back=30
while true; do
  [ -e $X/STOP_push_r2 ] && { echo STOP_push_r2; break; }
  (cd $X/crop5 && ls | grep -v '\.tmp\.npz$' | grep '\.npz$' | head -600) > $X/logs/batch.txt
  if [ -s $X/logs/batch.txt ]; then
    awk 'NR%2==1' $X/logs/batch.txt > $X/logs/batch_a.txt; awk 'NR%2==0' $X/logs/batch.txt > $X/logs/batch_b.txt
    rsync -a --files-from=$X/logs/batch_a.txt -e "$N" $X/crop5/ nano5b:$R/crop5/ 2>>$X/logs/push_r2_err.log & PA=$!
    rsync -a --files-from=$X/logs/batch_b.txt -e "$N" $X/crop5/ nano5b:$R/crop5/ 2>>$X/logs/push_r2_err.log & PB=$!
    wait $PA; RA=$?; wait $PB; RB=$?
    if [ $RA -eq 0 ] && [ $RB -eq 0 ]; then
      sed 's/\.npz$//' $X/logs/batch.txt >> $P; (cd $X/crop5 && xargs rm -f < $X/logs/batch.txt)
      echo "$(date '+%F %T') pushed $(wc -l < $X/logs/batch.txt) (total $(wc -l < $P))"; back=30; continue
    else
      echo "$(date '+%F %T') push failed, backoff $back s"; sleep $back; back=$(( back < 600 ? back * 2 : 600 )); continue
    fi
  fi
  if [ -e $X/PUSH_FINAL ] && [ -z "$(ls $X/crop5)" ] && [ -z "$(ssh -o BatchMode=yes $CTH "ls $CTX/crop5")" ]; then
    echo "$(date '+%F %T') R2_PUSH_DONE total $(wc -l < $P)"; break
  fi
  sleep 30
done
