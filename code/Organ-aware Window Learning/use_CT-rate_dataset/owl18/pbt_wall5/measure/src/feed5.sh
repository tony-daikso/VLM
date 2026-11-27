#!/bin/bash
# pbt_wall5 measure feeder (runs on the Mac, nothing stored on the Mac): CT-rate -> Spark tar pipe of the inputs for run5_crop.py
#   crop  = owl18/pbt_wall/masks/crop_int16/<id>.nii.gz   masks = owl18/masks/<id>.nii.gz
#   seg5  = owl18/airway_emb_5mm/seg5/<id>.b2             seg_thin = owl18/airway_emb_5mm/seg_thin/<id>.b2 (qc50 only)
# HDD files are copied to /dev/shm on CT-rate under the shared flock owl18/hdd.lock (short hold), streamed without the lock, deleted.
# usage: feed5.sh <ids-file-on-CT-rate> <spark-stage-dir> [batch=8] [max_ready=32] [qc-ids-file-on-CT-rate]
set -u
LIST=$1; ST=$2; B=${3:-8}; MAXR=${4:-32}; QC=${5:-}
O=/media/daikso/Tony/CT-rate/owl18
SP=/home/daikso_spark/Desktop/Tony/pbt_wall5_measure
SCR=$(mktemp -d)
ssh CT-rate "cat $LIST" > $SCR/all
[ -n "$QC" ] && ssh CT-rate "cat $QC" > $SCR/qc || : > $SCR/qc
{ ssh sparks "ls $SP/work/feat"; ssh CT-rate "ls $O/pbt_wall5/measure/work/feat"; } | grep json$ | sed 's/.json$//' | sort -u > $SCR/done
ssh sparks "ls $SP/work/feat_thinvs 2>/dev/null" | grep json$ | sed 's/.json$//' | sort -u > $SCR/qcdone
# todo = not done, or a qc id without its qc arms
awk 'FNR==NR{d[$1]=1;next} !($1 in d)' $SCR/done $SCR/all > $SCR/todo
for i in $(awk 'FNR==NR{d[$1]=1;next} !($1 in d)' $SCR/qcdone $SCR/qc); do grep -qx "$i" $SCR/todo || echo "$i" >> $SCR/todo; done
N=$(wc -l < $SCR/todo | tr -d ' ')
echo "$(date '+%F %T') feed5 start: $N ids (batch $B, max ready $MAXR) -> $ST"
ssh sparks "mkdir -p $ST/crop $ST/masks $ST/seg5 $ST/seg_thin"
k=0
while read -r -a ids; do
  [ ${#ids[@]} -eq 0 ] && continue
  while true; do
    nr=$(ssh sparks "ls $ST | grep -c '^READY_'")
    [ "$nr" -lt "$MAXR" ] && break
    sleep 20
  done
  qcl=""
  for i in "${ids[@]}"; do grep -qx "$i" $SCR/qc && qcl="$qcl $i"; done
  t0=$(date +%s)
  ssh CT-rate "set -e; D=/dev/shm/pw5feed_\$\$; mkdir -p \$D/crop \$D/masks \$D/seg5 \$D/seg_thin
    flock $O/hdd.lock sh -c 'for i in ${ids[*]}; do cp $O/pbt_wall/masks/crop_int16/\$i.nii.gz '\$D'/crop/; cp $O/masks/\$i.nii.gz '\$D'/masks/; cp $O/airway_emb_5mm/seg5/\$i.b2 '\$D'/seg5/; done; for i in $qcl; do cp $O/airway_emb_5mm/seg_thin/\$i.b2 '\$D'/seg_thin/; done'
    tar cf - -C \$D . ; rm -rf \$D" | ssh sparks "cd $ST && tar xf - && for i in ${ids[*]}; do touch READY_\$i; done"
  rc=$?
  k=$((k + ${#ids[@]}))
  echo "$(date '+%F %T') batch rc=$rc ${#ids[@]} ids in $(( $(date +%s) - t0 )) s; fed $k/$N"
done < <(xargs -n $B < $SCR/todo)
ssh sparks "touch $ST/FEED_DONE"
echo "$(date '+%F %T') feed5 done ($k ids)"
rm -rf $SCR
