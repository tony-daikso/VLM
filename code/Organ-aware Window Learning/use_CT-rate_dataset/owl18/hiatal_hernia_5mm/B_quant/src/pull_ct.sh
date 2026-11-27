#!/bin/bash
# Spark helper for the CT-rate half: take ids_ctr from the END (CT-rate's own run goes from the front), pull 5 mm vol5 + 5 mm mask
# for 60 ids at a time (one tar stream), compute features with the same hh5_quant.py, delete the pulled files.
# Stops when lists/STOP_PULL exists.  Output: work/pull/p<k>.pkl ; ids in work/pull/p<k>.done
cd ~/Desktop/Tony/hiatal_hernia_5mm/B_quant
R=pullroot; mkdir -p $R/vol5 $R/masks work/pull; ln -sfn ~/Desktop/Tony/all5mm/src $R/src
PY=~/Desktop/Tony/radar_env/bin/python
tac lists/ids_ctr.txt > lists/ids_ctr_rev.txt
k=0
while [ ! -f lists/STOP_PULL ]; do
  cat work/pull/*.done 2>/dev/null | sort > lists/_pdone.txt
  grep -vxF -f lists/_pdone.txt lists/ids_ctr_rev.txt | head -60 > lists/_pb.txt
  [ -s lists/_pb.txt ] || break
  k=$((k+1))
  mkdir -p $R/stage_$k
  ssh daikso@192.168.0.189 'cd /media/daikso/Tony/CT-rate/owl18/all5mm && while read c; do for f in vol5/$c.npz vol5/$c.nii.gz features/masks/$c.nii.gz; do [ -f $f ] && echo $f; done; done | tar cf - -T -' < lists/_pb.txt | tar xf - -C $R/stage_$k
  mv $R/stage_$k/vol5/* $R/vol5/; mv $R/stage_$k/features/masks/* $R/masks/; rm -rf $R/stage_$k
  cp lists/_pb.txt work/pull/p$k.ids
  OMP_NUM_THREADS=2 nice -n 10 $PY src/hh5_quant.py --ids work/pull/p$k.ids --all5 $(pwd)/$R --masks $R/masks \
     --md5 lists/md5_nano5.txt,lists/md5_redo_bin_spark.txt,lists/md5_rerun_spark.txt --out work/pull/p$k.pkl --workers 6 > work/pull/p$k.log 2>&1 \
     && cp work/pull/p$k.ids work/pull/p$k.done
  while read c; do rm -f $R/vol5/$c.npz $R/vol5/$c.nii.gz $R/masks/$c.nii.gz; done < work/pull/p$k.ids
  echo "$(date +%T) batch $k done_total $(cat work/pull/*.done | wc -l) $(tail -1 work/pull/p$k.log)"
done
echo PULL_STOPPED
