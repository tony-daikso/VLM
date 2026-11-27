#!/bin/bash
# Spark driver: subset ids whose vol5 lives on Spark (2,017; incl. redo_bin / rerun fixes). CPU only, nice 10, OMP 2. Resumable.
# mask = nod5/masks5 (md5-identical copy of CT-rate all5mm/features/masks; md5 recorded per case and re-checked on CT-rate).
cd $HOME/Desktop/Tony/mosaic_5mm/B_hetero
PY=$HOME/Desktop/Tony/radar_env/bin/python; A=$HOME/Desktop/Tony/all5mm
OMP_NUM_THREADS=2 nice -n 10 $PY -W ignore -B src/mh5_extract.py --ids-file work/ids_spark.txt --out work/feat_spark.jsonl --mask-dir $HOME/Desktop/Tony/nod5/masks5 --vol-dirs $A/vol5_rerun,$A/vol5_redo,$A/vol5 --a5-src $A/src --workers 3 --host spark >> logs/extract_spark.log 2>&1
echo "exit $? $(date)" >> logs/driver.log; date > work/DONE_spark
