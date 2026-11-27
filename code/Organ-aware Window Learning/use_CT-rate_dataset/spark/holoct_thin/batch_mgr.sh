#!/bin/bash
# nano5 batch bookkeeping (polls every 10 min, one short ssh each time):
#  batch b = chunks (3b-3, 3b-2, 3b-1) -> when all three are READY on nano5: write manifest_batch<b>.csv + batch<b>.READY
#  when every id of batch b has a full row set in outputs/devthin_scores/scores_shard0of1.csv: rm the 3 raw chunk dirs, touch batch<b>.DONE
R=~/Desktop/Tony/holoct_thin
N=/work/u3254574/Tony/holoct/data_devthin
SC=/work/u3254574/Tony/holoct/outputs/devthin_scores/scores_shard0of1.csv
S="ssh -o BatchMode=yes -o ControlMaster=no -S $HOME/.ssh/cm-u3254574@nano5.nchc.org.tw:22 -o HostName=127.0.0.1 -o Port=9 nano5b"
for b in 1 2 3 4; do
  c=$(printf "%02d %02d %02d" $((3*b-3)) $((3*b-2)) $((3*b-1)))
  while true; do
    st=$($S "cd $N; if [ -e batch$b.DONE ]; then echo DONE; elif [ -e batch$b.READY ]; then
        n=\$(tail -n +2 manifest_batch$b.csv | cut -d, -f1 | sort -u > /tmp/hb_$b.ids; [ -s $SC ] && awk -F, 'NR>1 && \$3==\"lung_nodule\"{print \$1}' $SC | sort | uniq -c | awk '\$1==2{print \$2}' | grep -cxF -f /tmp/hb_$b.ids); echo SCORED \${n:-0} \$(wc -l < /tmp/hb_$b.ids);
      else r=0; for k in $c; do [ -e \$k.READY ] && r=\$((r+1)); done; echo WAIT \$r; fi")
    echo "$(date +%T) batch $b: $st"
    set -- $st
    if [ "$1" = DONE ]; then break; fi
    if [ "$1" = WAIT ] && [ "$2" = 3 ]; then
      $S "cd $N; (echo case_id,path; for k in $c; do tail -n +2 manifest_\$k.csv; done) > manifest_batch$b.csv && touch batch$b.READY && wc -l manifest_batch$b.csv"
      echo "$(date +%T) BATCH_READY $b"
    fi
    if [ "$1" = SCORED ] && [ "$2" = "$3" ]; then
      $S "cd $N; for k in $c; do rm -rf \$k; rm -f \$k.READY; touch \$k.DELETED; done; touch batch$b.DONE; du -sh $N"
      echo "$(date +%T) BATCH_DONE $b (raw deleted)"
      break
    fi
    sleep 600
  done
done
echo MGR_DONE $(date)
