#!/bin/bash
# d117_5mm_full (Spark): stream crop5 packs to nano5 in lists/nano_all.txt order.
#   pull: CT-rate crop5/*.npz (packed there by f_pack) -> Spark crop5/ (LAN, --remove-source-files, tmp files excluded)
#   push: next <=300 ids (list order) present locally -> nano5 crop5/ via the cm-nano5b2 master (1 session), retry with backoff;
#         pushed ids logged and deleted locally.  When every listed id is pushed or failed to pack -> TRANSFER_DONE on nano5.
F=$HOME/Desktop/Tony/d117_5mm_full
CT=daikso@192.168.0.189:/media/daikso/Tony/CT-rate/owl18/d117_5mm_full
N="ssh -o BatchMode=yes -o ControlPath=$HOME/.ssh/cm-nano5b2 -o ServerAliveInterval=30"
R=/work/u3254574/Tony/d117_5mm_full
L=$F/lists/nano_all.txt; P=$F/logs/pushed.txt; touch $P
mkdir -p $F/crop5
back=30
while true; do
  [ -e $F/STOP_push ] && { echo "STOP_push"; break; }
  python3 - "$L" "$P" "$F/crop5" > $F/logs/batch.txt <<'PY'
import sys, os
L, P, d = sys.argv[1:4]
done = set(open(P).read().split())
out = []
for i in (l.strip() for l in open(L)):
    if i and i not in done and os.path.exists(f"{d}/{i}.npz"):
        out.append(f"{i}.npz")
        if len(out) >= 600:
            break
print("\n".join(out)) if out else None
PY
  if grep -q . $F/logs/batch.txt; then
    awk 'NR%2==1' $F/logs/batch.txt > $F/logs/batch_a.txt; awk 'NR%2==0' $F/logs/batch.txt > $F/logs/batch_b.txt
    rsync -a --files-from=$F/logs/batch_a.txt -e "$N" $F/crop5/ nano5b:$R/crop5/ 2>>$F/logs/push_err.log & PA=$!
    rsync -a --files-from=$F/logs/batch_b.txt -e "$N" $F/crop5/ nano5b:$R/crop5/ 2>>$F/logs/push_err.log & PB=$!
    wait $PA; RA=$?; wait $PB; RB=$?
    if [ $RA -eq 0 ] && [ $RB -eq 0 ]; then
      sed 's/\.npz$//' $F/logs/batch.txt >> $P
      (cd $F/crop5 && xargs rm -f < $F/logs/batch.txt)
      echo "$(date '+%F %T') pushed $(wc -l < $F/logs/batch.txt) (total $(wc -l < $P))"
      back=30
      continue
    else
      echo "$(date '+%F %T') push failed, backoff $back s"; sleep $back; back=$(( back < 600 ? back * 2 : 600 )); continue
    fi
  fi
  # nothing to push: finished?
  npk=$(cat $F/logs/failed_pack_spark.jsonl $F/logs/failed_pack_ct_pulled.jsonl 2>/dev/null | wc -l)
  if [ $(( $(grep -c . $P) + npk )) -ge $(grep -c . $L) ] || { [ -e $F/logs/DONE_pack_spark.json ] && $N nano5b true && ssh -o BatchMode=yes daikso@192.168.0.189 "test -e /media/daikso/Tony/CT-rate/owl18/d117_5mm_full/logs/DONE_pack_ct.json" && [ -z "$(ls $F/crop5)" ] && [ -z "$(ssh -o BatchMode=yes daikso@192.168.0.189 'ls /media/daikso/Tony/CT-rate/owl18/d117_5mm_full/crop5 | grep -v tmp' )" ]; }; then
    $N nano5b "mkdir -p $R/out/logs && touch $R/out/logs/TRANSFER_DONE" && echo "$(date '+%F %T') TRANSFER_DONE" && break
  fi
  sleep 30
done
