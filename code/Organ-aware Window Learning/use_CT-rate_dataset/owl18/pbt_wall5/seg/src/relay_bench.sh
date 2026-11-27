#!/bin/bash
# Mac relay for the ONE nano5 benchmark (nothing stored on the Mac; tar pipes only).
#  ship <list>  : CT-rate stage/<id>.npz of the ids in <list> -> nano5 stage/ (+ list as lists/bench.txt)
#  back         : nano5 emb/ masks/ logs -> CT-rate emb/ masks/ (source tagged in logs/nano5_bench_back.txt), then delete
#                 the shipped stage copies on nano5 (CT-rate keeps the originals)
CT=/media/daikso/Tony/CT-rate/owl18/pbt_wall5/seg
NW=/work/james128333/Tony/pbt_wall5/seg
ssh -O check nano5 2>/dev/null || { echo "nano5 ControlMaster down -> user must log in"; exit 3; }
case $1 in
ship)
  t0=$(date +%s)
  sed 's/$/.npz/' "$2" | ssh CT-rate "cd $CT/stage && tar cf - -T -" | ssh nano5 "cd $NW/stage && tar xf -"
  echo "pipe rc ${PIPESTATUS[*]}"
  ssh nano5 "cat > $NW/lists/bench.txt" < "$2"
  n=$(wc -l < "$2" | tr -d ' '); dt=$(( $(date +%s) - t0 ))
  mb=$(ssh nano5 "cd $NW/stage && du -cm \$(sed 's/\$/.npz/' $NW/lists/bench.txt) | tail -1 | cut -f1")
  echo "$(date '+%F %T') shipped $n stage files ($mb MB) in $dt s -> $(awk -v m=$mb -v t=$dt 'BEGIN{printf "%.1f", m/t}') MB/s" | tee -a /dev/stderr | ssh CT-rate "cat >> $CT/logs/relay_bench.log"
  ;;
back)
  ssh nano5 "cd $NW && tar cf - emb masks" | ssh CT-rate "mkdir -p $CT/nano5_back && cd $CT/nano5_back && tar xf -"
  ssh CT-rate "cd $CT/nano5_back && for d in emb masks; do for f in \$(ls \$d); do [ -e $CT/\$d/\$f ] || mv \$d/\$f $CT/\$d/\$f; done; done; ls emb masks | head; ls $CT/emb | wc -l"
  ssh nano5 "cd $NW/emb && ls" | sed 's/.npz$//' | ssh CT-rate "cat >> $CT/logs/nano5_bench_back.txt"
  ssh nano5 "cd $NW/logs && tar cf - ." | ssh CT-rate "mkdir -p $CT/logs/nano5 && cd $CT/logs/nano5 && tar xf -"
  ssh nano5 "cd $NW/stage && rm -f \$(sed 's/\$/.npz/' $NW/lists/bench.txt)"
  echo "$(date '+%F %T') pulled back nano5 benchmark outputs" | ssh CT-rate "cat >> $CT/logs/relay_bench.log"
  ;;
esac
