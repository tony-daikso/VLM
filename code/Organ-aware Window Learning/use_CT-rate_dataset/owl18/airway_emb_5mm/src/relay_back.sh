#!/bin/bash
# Mac relay back: nano5 emb5 / emb_thin / seg5 / seg_thin / logs -> CT-rate airway_emb_5mm (final storage + CT-rate quant post),
# and seg5 (Spark-prepped ids) + seg_thin -> Spark (Spark quant post).  Tar pipes, nothing stored on the Mac.
# Exits when nano5 logs/ALL_EXTRACT_DONE exists (touched after the main job) and nothing is left to send.
N=/work/james128333/Tony/airway_emb_5mm
C=/media/daikso/Tony/CT-rate/owl18/airway_emb_5mm
SP=/home/daikso_spark/Desktop/Tony/airway_emb_5mm
SCR=$(dirname "$0")/rb
mkdir -p "$SCR"
send() {  # host dstroot dir filter-list(optional)
  local H=$1 D=$2 d=$3 F=$4
  ssh nano5 "mkdir -p $N/$d; cd $N/$d && find . -maxdepth 1 \( -name '*.npz' -o -name '*.b2' \) ! -name '*.tmp*' -printf '%f\n' | sort" > "$SCR/s.lst"
  ssh $H "mkdir -p $D/$d; cd $D/$d && find . -maxdepth 1 \( -name '*.npz' -o -name '*.b2' \) -printf '%f\n' | sort" > "$SCR/d.lst"
  comm -23 "$SCR/s.lst" "$SCR/d.lst" > "$SCR/t.lst"
  if [ -n "$F" ]; then grep -F -f "$F" "$SCR/t.lst" > "$SCR/t2.lst"; mv "$SCR/t2.lst" "$SCR/t.lst"; fi
  local n=$(wc -l < "$SCR/t.lst" | tr -d ' ')
  if [ "$n" -gt 0 ]; then
    head -400 "$SCR/t.lst" > "$SCR/b.lst"
    ssh nano5 "cd $N/$d && tar cf - -T -" < "$SCR/b.lst" | ssh $H "mkdir -p $D/incoming_$d && cd $D/incoming_$d && tar xf - && find . -maxdepth 1 -type f -exec mv -t $D/$d/ {} +"
    echo "$(date '+%F %T') $H $d sent $(wc -l < "$SCR/b.lst" | tr -d ' ') of $n" >> "$SCR/relay_back.log"
    SENT=1
  fi
}
sed 's/$/./' $(dirname "$0")/../ids_spark.txt > "$SCR/spark_ids.pat"
while true; do
  if ! ssh -O check nano5 2>/dev/null; then echo "$(date) nano5 socket gone" >> "$SCR/relay_back.log"; exit 3; fi
  fin=$(ssh nano5 "ls $N/logs/ALL_EXTRACT_DONE 2>/dev/null | wc -l")
  SENT=0
  for d in emb_thin seg_thin emb5 seg5; do send CT-rate $C $d; done
  send sparks $SP seg_thin
  send sparks $SP seg5 "$SCR/spark_ids.pat"
  if [ "$SENT" = 0 ]; then
    if [ "$fin" -gt 0 ]; then
      ssh nano5 "cd $N/logs && tar cf - ." | ssh CT-rate "mkdir -p $C/from_nano5_logs && cd $C/from_nano5_logs && tar xf -"
      echo "$(date '+%F %T') ALL BACK" >> "$SCR/relay_back.log"; exit 0
    fi
    sleep 90
  fi
done
