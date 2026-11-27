#!/bin/bash
# Spark: process ids_spark as their 5 mm masks arrive in masks5/ (copied from CT-rate all5mm/features/masks); chunks -> work/chunks/
cd ~/Desktop/Tony/hiatal_hernia_5mm/B_quant
mkdir -p work/chunks
PY=~/Desktop/Tony/radar_env/bin/python
k=0
while true; do
  cat work/chunks/*.done 2>/dev/null | sort > lists/_done.txt
  find masks5 -maxdepth 1 -name '*.nii.gz' -mmin +0.2 -printf '%f\n' | sed 's/\.nii\.gz$//' | sort > lists/_have.txt
  comm -12 lists/_have.txt <(sort lists/ids_spark.txt) | comm -23 - lists/_done.txt > lists/_todo.txt
  nd=$(wc -l < lists/_done.txt); nt=$(wc -l < lists/_todo.txt)
  echo "$(date '+%F %T') done=$nd todo_ready=$nt"
  [ "$nd" -ge "$(wc -l < lists/ids_spark.txt)" ] && break
  if [ "$nt" -lt 200 ] && [ -n "$(pgrep -f 'rsync -a --files-from' ; pgrep -f 'tar xf - -C masks5')" ]; then sleep 120; continue; fi
  [ "$nt" -eq 0 ] && { echo "nothing ready and no copy running -> stop"; break; }
  k=$((k+1)); cp lists/_todo.txt work/chunks/c$k.ids
  OMP_NUM_THREADS=2 nice -n 10 $PY src/hh5_quant.py --ids work/chunks/c$k.ids --all5 /home/daikso_spark/Desktop/Tony/all5mm --masks masks5 \
     --md5 lists/md5_nano5.txt,lists/md5_redo_bin_spark.txt,lists/md5_rerun_spark.txt --out work/chunks/c$k.pkl --workers 8 && cp work/chunks/c$k.ids work/chunks/c$k.done
done
$PY -c "
import pandas as pd, glob
Q=pd.concat([pd.read_pickle(f) for f in sorted(glob.glob('work/chunks/c*.pkl'))]); Q=Q[~Q.index.duplicated(keep='last')]
Q.to_pickle('work/quant_spark.pkl'); print('quant_spark', len(Q))
"
echo ALL_DONE
