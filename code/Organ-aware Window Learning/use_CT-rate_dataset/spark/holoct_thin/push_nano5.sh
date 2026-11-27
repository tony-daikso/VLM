#!/bin/bash
# Relay staged thin dev chunks (Spark stage/XX, from HF) to nano5 /work/.../data_devthin/XX over the existing ControlMaster
# (ONE connection at a time).  nano5 residency cap: push a chunk only if (GB already on nano5 + chunk GB) <= CAP_GB.
# After a chunk is pushed + verified (file count + bytes), it is deleted on Spark and marked CONSUMED (feeder continues).
R=~/Desktop/Tony/holoct_thin
N=/work/u3254574/Tony/holoct/data_devthin
CAP_GB=${CAP_GB:-118}
S="ssh -o BatchMode=yes -o ControlMaster=no -S $HOME/.ssh/cm-u3254574@nano5.nchc.org.tw:22 -o HostName=127.0.0.1 -o Port=9 nano5b"
$S "mkdir -p $N" || exit 1
for L in $(ls $R/chunks/ids_*.txt | sort); do
  k=$(basename $L .txt); k=${k#ids_}
  [ -e $R/stage/$k.PUSHED ] && continue
  while [ ! -e $R/stage/$k.READY ]; do sleep 30; done
  gb=$(du -sb $R/stage/$k | awk '{printf "%d", $1/2^30+1}')
  bytes=$(find $R/stage/$k -name '*.nii.gz' -printf '%s\n' | awk '{s+=$1} END{print s}')
  while true; do
    on=$($S "du -sb $N 2>/dev/null" | awk '{printf "%d", $1/2^30}')
    [ -n "$on" ] && [ $((on + gb)) -le $CAP_GB ] && break
    sleep 120
  done
  t0=$(date +%s)
  ok=0
  for tries in 1 2 3; do
    tar -C $R/stage/$k -cf - dataset | $S "mkdir -p $N/$k && tar -C $N/$k -xf -" && ok=1 && break
    echo "push $k try $tries failed"; sleep 60
  done
  [ $ok = 1 ] || { echo "push $k FAILED"; exit 1; }
  rb=$($S "find $N/$k -name '*.nii.gz' -printf '%s\n' | awk '{s+=\$1} END{print s}'")
  [ "$rb" = "$bytes" ] || { echo "push $k byte mismatch $rb vs $bytes"; exit 1; }
  (echo case_id,path; while read v; do sp=${v%_*}; s=${sp%_*}; echo "$v,$N/$k/dataset/train_fixed/$s/$sp/$v.nii.gz"; done < $L) | $S "cat > $N/manifest_$k.csv && touch $N/$k.READY"
  dt=$(( $(date +%s)-t0 ))
  echo "$(date +%T) pushed $k ${gb}GB in ${dt}s ($(( bytes/2**20/(dt+1) )) MB/s); nano5 resident before ${on}GB"
  rm -rf $R/stage/$k; rm -f $R/stage/$k.READY; touch $R/stage/$k.PUSHED $R/stage/$k.CONSUMED
done
echo PUSH_DONE $(date)
