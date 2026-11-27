#!/bin/bash
# D stage relay (Spark side): CT-rate-only vol5 ids, processed in reverse order in chunks of 40.
# Per chunk: ONE hold of owl18/hdd.lock on CT-rate streams the 40 vol5 files + their all5mm 5 mm masks as a tar (path-preserving:
# relay/all5mm/vol5, relay/all5mm/features/masks), Spark CPU computes (mh5_extract.py, nice 10, OMP 2), chunk deleted afterwards.
# Byte copies only (no conversion); mask md5 is re-checked against CT-rate all5mm in d_stack.py. Next chunk prefetched meanwhile.
# Skips ids already done on CT-rate (forward run) or here. Resumable; STOP file = stop.
cd $HOME/Desktop/Tony/mosaic_5mm/D_full_stack
PY=$HOME/Desktop/Tony/radar_env/bin/python; A=$HOME/Desktop/Tony/all5mm; R=relay; CT=daikso@192.168.0.189
RT=/media/daikso/Tony/CT-rate/owl18; OUT=work/feat_full_relay.jsonl; mkdir -p $R logs
fetch() {  # $1 = chunk id file, $2 = dest dir
  mkdir -p $2
  rel=$(sed "s#^#all5mm/features/masks/#; s#\$#.nii.gz#" $1 | tr '\n' ' ')
  vol=$(while read v; do grep -m1 "/$v\." work/ct_vol5_files.txt | sed "s#^$RT/##"; done < $1 | tr '\n' ' ')
  ssh -o BatchMode=yes $CT "cd $RT && flock $RT/hdd.lock tar cf - $vol $rel" | tar xf - -C $2
}
next_chunk() {  # writes next 40 not-done ids (reverse order) to $1; returns 1 if none
  ssh -o BatchMode=yes $CT "grep -o '\"volume\": \"[^\"]*\"' $RT/mosaic_5mm/D_full_stack/work/feat_full_ct.jsonl" | sed 's/.*: "//; s/"//' > work/_ct_done.txt
  { cat work/_ct_done.txt; grep -v '"error"' $OUT 2>/dev/null | grep -o '"volume": "[^"]*"' | sed 's/.*: "//; s/"//'; cat work/_inflight.txt 2>/dev/null; } | sort -u > work/_done_all.txt
  tac work/ids_full_ct.txt | grep -vxFf work/_done_all.txt | head -40 > $1
  [ -s $1 ]
}
i=0; : > work/_inflight.txt
next_chunk work/chunk_$i.txt || exit 0; cat work/chunk_$i.txt >> work/_inflight.txt; fetch work/chunk_$i.txt $R/c$i
while true; do
  [ -f work/STOP_relay ] && break
  j=$((i+1)); have_next=0
  if next_chunk work/chunk_$j.txt; then cat work/chunk_$j.txt >> work/_inflight.txt; ( fetch work/chunk_$j.txt $R/c$j ) & FP=$!; have_next=1; fi
  OMP_NUM_THREADS=2 nice -n 10 $PY -W ignore -B src/mh5_extract.py --ids-file work/chunk_$i.txt --out $OUT --mask-dir $PWD/$R/c$i/all5mm/features/masks --vol-dirs $PWD/$R/c$i/all5mm/vol5 --a5-src $A/src --workers 5 --host spark_relay >> logs/extract_relay.log 2>&1
  rm -rf $R/c$i work/chunk_$i.txt
  [ $have_next -eq 1 ] || break
  wait $FP; i=$j
done
echo "relay end $(date)" >> logs/driver.log; date > work/DONE_relay
