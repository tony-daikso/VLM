#!/bin/bash
# nod_xres: CT-rate owl18/ft_cache (thin C / MC / meta) -> nano5b /work/u3254574/Tony/nod_xres/data_thin, relayed through Spark
# (tar stream, no staging on Spark). Only the 15,420 train ids of lists/train_ids.txt (checked train-only against owl18/split.csv).
# Chunks of 500 ids; a chunk is done when every file's size on nano5b equals the CT-rate size (DONE marker under logs/). Resumable.
set -u
H=~/Desktop/Tony/nod_xres/det_infer
CT=daikso@192.168.0.189
SRC=/media/daikso/Tony/CT-rate/owl18/ft_cache
DST=/work/u3254574/Tony/nod_xres/data_thin
mkdir -p $H/logs/xfer $H/lists/chunks
scp -q $CT:/media/daikso/Tony/CT-rate/owl18/nod_xres/det_infer/lists/train_ids.txt $H/lists/train_ids.txt
N=$(wc -l < $H/lists/train_ids.txt); [ "$N" = 15420 ] || { echo "id list $N != 15420"; exit 2; }
grep -v '^train_' $H/lists/train_ids.txt && { echo "non-train id"; exit 2; }
split -l 500 -d -a 2 $H/lists/train_ids.txt $H/lists/chunks/ids_
ssh -o BatchMode=yes nano5b "mkdir -p $DST/C $DST/MC $DST/meta"
for f in $H/lists/chunks/ids_*; do
  k=$(basename $f)
  [ -f $H/logs/xfer/DONE_$k ] && continue
  awk '{print "C/"$1".b2"; print "MC/"$1".b2"; print "meta/"$1".json"}' $f > $H/lists/chunks/files_$k
  for try in 1 2 3; do
    t=$(date +%s)
    ssh $CT "tar -C $SRC -cf - -T -" < $H/lists/chunks/files_$k | ssh -o BatchMode=yes nano5b "tar -C $DST -xf -"
    ssh $CT "cd $SRC && stat -c '%n %s' \$(cat)" < $H/lists/chunks/files_$k | sort > $H/logs/xfer/src_$k.txt
    ssh -o BatchMode=yes nano5b "cd $DST && stat -c '%n %s' \$(cat)" < $H/lists/chunks/files_$k 2>/dev/null | sort > $H/logs/xfer/dst_$k.txt
    if cmp -s $H/logs/xfer/src_$k.txt $H/logs/xfer/dst_$k.txt && [ $(wc -l < $H/logs/xfer/src_$k.txt) = $((3 * $(wc -l < $f))) ]; then
      B=$(awk '{s+=$2} END {print s}' $H/logs/xfer/src_$k.txt)
      echo "$k ok files $(wc -l < $H/logs/xfer/src_$k.txt) bytes $B sec $(( $(date +%s) - t )) $(date '+%F %T')" | tee -a $H/logs/xfer/progress.log
      touch $H/logs/xfer/DONE_$k; break
    fi
    echo "$k try $try size mismatch $(date '+%F %T')" | tee -a $H/logs/xfer/progress.log
  done
done
ND=$(ls $H/logs/xfer/DONE_ids_* 2>/dev/null | wc -l); NC=$(ls $H/lists/chunks/ids_* | wc -l)
if [ "$ND" = "$NC" ]; then
  TOT=$(cat $H/logs/xfer/src_ids_*.txt | awk '{s+=$2; n++} END {printf "files %d bytes %d (%.1f GB)", n, s, s/1e9}')
  NV=$(cat $H/lists/chunks/ids_* | wc -l)
  scp -q $H/lists/train_ids.txt nano5b:$DST/train_ids.txt
  ssh -o BatchMode=yes nano5b "printf 'cases %s (train only, owl18/ft_cache thin C+MC+meta, 1.5 mm iso crop of the thin volume)\n%s\nverified: per-file size equal to CT-rate source\nwritten %s by nod_xres det_infer (B)\n' '$NV' '$TOT' '$(date '+%F %T')' > $DST/READY"
  echo "ALL DONE $NV cases $TOT" | tee -a $H/logs/xfer/progress.log
else
  echo "INCOMPLETE $ND / $NC chunks" | tee -a $H/logs/xfer/progress.log
fi
