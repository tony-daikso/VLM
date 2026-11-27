#!/bin/bash
# Spark: re-extract ids listed in work/ids_retry_full.txt (CT-rate-resident vol5) by one locked tar relay. CPU, nice 10, OMP 2.
cd $HOME/Desktop/Tony/mosaic_5mm/D_full_stack
PY=$HOME/Desktop/Tony/radar_env/bin/python; A=$HOME/Desktop/Tony/all5mm; CT=daikso@192.168.0.189; RT=/media/daikso/Tony/CT-rate/owl18
[ -s work/ids_retry_full.txt ] || exit 0
D=relay/retry; rm -rf $D; mkdir -p $D
rel=$(sed "s#^#all5mm/features/masks/#; s#\$#.nii.gz#" work/ids_retry_full.txt | tr '\n' ' ')
vol=$(while read v; do grep -m1 "/$v\." work/ct_vol5_files.txt | sed "s#^$RT/##"; done < work/ids_retry_full.txt | tr '\n' ' ')
ssh -o BatchMode=yes $CT "cd $RT && flock $RT/hdd.lock tar cf - $vol $rel" | tar xf - -C $D
OMP_NUM_THREADS=2 nice -n 10 $PY -W ignore -B src/mh5_extract.py --ids-file work/ids_retry_full.txt --out work/feat_full_relay.jsonl --mask-dir $PWD/$D/all5mm/features/masks --vol-dirs $PWD/$D/all5mm/vol5 --a5-src $A/src --workers 5 --host spark_relay >> logs/extract_relay.log 2>&1
rm -rf $D
