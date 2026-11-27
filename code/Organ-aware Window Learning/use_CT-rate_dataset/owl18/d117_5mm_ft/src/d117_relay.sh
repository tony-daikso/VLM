#!/bin/bash
# d117_5mm_ft: relay raw CT-RATE .nii.gz from the CT-rate CTDATA HDD to Spark raw/ready (Mac = pipe only, nothing stored).
# Batches of B files; each batch read under flock on owl18/hdd.lock; Spark side extracts to raw/inc then mv -> raw/ready
# (so the prep only ever sees complete files). Keeps at most MAXR files waiting in raw/ready. Skips ids already staged.
# usage: d117_relay.sh <ordered ids file on Spark (relative to d117 root)>
ORD=$1; B=${B:-12}; MAXR=${MAXR:-48}
SR=/home/daikso_spark/Desktop/Tony/d117_5mm_ft
LOCK=/media/daikso/Tony/CT-rate/owl18/hdd.lock
say() { echo "[$(date '+%F %T')] $*"; }
# todo = ids in order whose stage file is missing and that are not already in ready/
TODO=$(ssh sparks "cd $SR && while read i r; do d=stage_ft; [ \"\$r\" = pilot ] && d=stage5; [ -f \$d/\$i.npz ] || [ -f raw/ready/\$i.nii.gz ] || echo \$i; done < $ORD")
N=$(echo "$TODO" | grep -c .); say "relay: $N to send"
k=0
while read -r -a batch; do
  [ ${#batch[@]} -eq 0 ] && continue
  while :; do
    n=$(ssh -n sparks "ls $SR/raw/ready | wc -l; [ -f $SR/STOP ] && echo STOP" | tr '\n' ' ')
    case "$n" in *STOP*) say "STOP"; exit 0;; esac
    [ "${n%% *}" -lt "$MAXR" ] && break
    sleep 20
  done
  paths=""
  for i in "${batch[@]}"; do
    IFS=_ read -r sp num s rec <<< "$i"
    [ "$sp" = train ] && dd=train_fixed || dd=valid_fixed
    paths="$paths $dd/${sp}_$num/${sp}_${num}_$s/$i.nii.gz"
  done
  ssh -n CT-rate "cd /media/daikso/CTDATA/CT-RATE/dataset && flock $LOCK tar cf - --ignore-failed-read $paths 2>/dev/null" \
    | ssh sparks "mkdir -p $SR/raw/inc && tar xf - -C $SR/raw/inc --transform='s|.*/||' && mv $SR/raw/inc/*.nii.gz $SR/raw/ready/ 2>/dev/null; true"
  for i in "${batch[@]}"; do
    :
  done
  miss=$(ssh -n sparks "cd $SR && for i in ${batch[*]}; do d=stage_ft; [ -f raw/ready/\$i.nii.gz ] || [ -f stage_ft/\$i.npz ] || [ -f stage5/\$i.npz ] || echo \$i; done")
  [ -n "$miss" ] && { say "missing after relay: $miss"; echo "$miss" | ssh sparks "cat >> $SR/logs/relay_failed.txt"; }
  k=$((k + ${#batch[@]}))
  [ $((k % 240)) -lt $B ] && say "relayed $k/$N"
done < <(echo "$TODO" | grep . | xargs -n $B)
ssh -n sparks "touch $SR/logs/RELAY_DONE"; say "relay done $k"
