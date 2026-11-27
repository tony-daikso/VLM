#!/bin/bash
# helper for xfer_thin.sh: same per-chunk transfer + size check, chunks in DESCENDING order; takes chunk j only while the
# ascending main script's current chunk (highest existing files_ids_k) is < j-2, so the two never write the same chunk.
set -u
H=~/Desktop/Tony/nod_xres/det_infer
CT=daikso@192.168.0.189
SRC=/media/daikso/Tony/CT-rate/owl18/ft_cache
DST=/work/u3254574/Tony/nod_xres/data_thin
for f in $(ls -r $H/lists/chunks/ids_*); do
  k=$(basename $f); j=$((10#${k#ids_}))
  [ -f $H/logs/xfer/DONE_$k ] && continue
  cur=$(ls $H/lists/chunks/files_ids_* 2>/dev/null | sed 's/.*files_ids_//' | sort -n | tail -1); cur=$((10#${cur:-0}))
  [ $cur -lt $((j - 2)) ] || { echo "rev: stop at $k (main at $cur)" | tee -a $H/logs/xfer/progress.log; break; }
  awk '{print "C/"$1".b2"; print "MC/"$1".b2"; print "meta/"$1".json"}' $f > $H/lists/chunks/rfiles_$k
  for try in 1 2 3; do
    t=$(date +%s)
    ssh $CT "tar -C $SRC -cf - -T -" < $H/lists/chunks/rfiles_$k | ssh -o BatchMode=yes nano5b "tar -C $DST -xf -"
    ssh $CT "cd $SRC && stat -c '%n %s' \$(cat)" < $H/lists/chunks/rfiles_$k | sort > $H/logs/xfer/src_$k.txt
    ssh -o BatchMode=yes nano5b "cd $DST && stat -c '%n %s' \$(cat)" < $H/lists/chunks/rfiles_$k 2>/dev/null | sort > $H/logs/xfer/dst_$k.txt
    if cmp -s $H/logs/xfer/src_$k.txt $H/logs/xfer/dst_$k.txt && [ $(wc -l < $H/logs/xfer/src_$k.txt) = $((3 * $(wc -l < $f))) ]; then
      B=$(awk '{s+=$2} END {print s}' $H/logs/xfer/src_$k.txt)
      echo "$k ok(rev) files $(wc -l < $H/logs/xfer/src_$k.txt) bytes $B sec $(( $(date +%s) - t )) $(date '+%F %T')" | tee -a $H/logs/xfer/progress.log
      touch $H/logs/xfer/DONE_$k; break
    fi
    echo "$k try $try size mismatch (rev) $(date '+%F %T')" | tee -a $H/logs/xfer/progress.log
  done
done
echo "rev helper exit $(date '+%F %T')" >> $H/logs/xfer/progress.log
