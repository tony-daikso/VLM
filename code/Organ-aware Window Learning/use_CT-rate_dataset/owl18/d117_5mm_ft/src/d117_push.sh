#!/bin/bash
# v3: Spark -> nano5b push of finished COMPACT stage files (stage_c; atomic os.replace in d117_prep, *.tmp.npz excluded).
# ALL traffic on the second ssh master (ControlPath ~/.ssh/cm-nano5b2; the main master is left to other sessions); 2 parallel rsync
# streams (my total sessions on that master <= 4), BatchMode (never falls back to a password login), retry with backoff on
# failure; files confirmed on nano5 are listed in logs/pushed.txt. Ends after DONE_prep_<tag>.json and a final pass
# (touches logs/PUSH_DONE and logs/TRANSFER_DONE on nano5). STOP file honoured.
R=$HOME/Desktop/Tony/d117_5mm_ft
N=/work/u3254574/Tony/d117_5mm_ft
TAG=${1:-main2}
SSH="ssh -o BatchMode=yes -o ControlPath=$HOME/.ssh/cm-nano5b2"
cd $R
touch logs/pushed.txt
back=30
until $SSH -n nano5b "mkdir -p $N/stage_c $N/logs"; do sleep $back; back=$(( back < 600 ? back * 2 : 600 )); done
while :; do
  [ -f STOP ] && break
  fin=0; [ -f logs/DONE_prep_$TAG.json ] && fin=1
  ls stage_c | grep -v '\.tmp\.npz$' | sort > logs/push_all.txt
  # pending files in priority order (lists/relay_order.txt: QC, monitor, train, then pilot)
  comm -23 logs/push_all.txt <(sort -u logs/pushed.txt) > logs/push_pend.txt
  awk 'NR==FNR{p[$1]=1; next} (($1".npz") in p){print $1".npz"}' logs/push_pend.txt lists/relay_order.txt | head -200 > logs/push_todo.txt
  if [ -s logs/push_todo.txt ]; then
    awk 'NR%2==1' logs/push_todo.txt > logs/push_a.txt; awk 'NR%2==0' logs/push_todo.txt > logs/push_b.txt
    rsync -a -e "$SSH" --files-from=logs/push_a.txt stage_c/ nano5b:$N/stage_c/ & PA=$!
    rsync -a -e "$SSH" --files-from=logs/push_b.txt stage_c/ nano5b:$N/stage_c/ & PB=$!
    wait $PA; RA=$?; wait $PB; RB=$?
    [ $RA = 0 ] && cat logs/push_a.txt >> logs/pushed.txt
    [ $RB = 0 ] && cat logs/push_b.txt >> logs/pushed.txt
    echo "[$(date '+%F %T')] batch $(wc -l < logs/push_todo.txt) (rc $RA/$RB); total $(sort -u logs/pushed.txt | wc -l)"
    if [ $RA != 0 ] || [ $RB != 0 ]; then sleep $back; back=$(( back < 600 ? back * 2 : 600 )); else back=30; fi
  elif [ $fin = 1 ]; then
    until $SSH -n nano5b "touch $N/logs/PUSH_DONE $N/logs/TRANSFER_DONE"; do sleep $back; done
    echo "[$(date '+%F %T')] PUSH_DONE"; break
  else
    sleep 60
  fi
done
