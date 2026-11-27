#!/bin/bash
# D stage full extraction, Spark part: 13,232 ids (Spark-local vol5 incl. redo_bin / rerun). CPU only, nice 10, OMP 2. Resumable.
# masks: nod5/masks5 (md5 copy of all5mm) or B_hetero/work/masks_from_ct_all5mm (byte copies of CT-rate all5mm masks, 64 ids).
cd $HOME/Desktop/Tony/mosaic_5mm/D_full_stack
PY=$HOME/Desktop/Tony/radar_env/bin/python; A=$HOME/Desktop/Tony/all5mm
OMP_NUM_THREADS=2 nice -n 10 $PY -W ignore -B src/mh5_extract.py --ids-file work/ids_full_spark.txt --out work/feat_full_spark.jsonl --mask-dir $HOME/Desktop/Tony/nod5/masks5,$HOME/Desktop/Tony/mosaic_5mm/B_hetero/work/masks_from_ct_all5mm --vol-dirs $A/vol5_rerun,$A/vol5_redo,$A/vol5 --a5-src $A/src --workers 3 --host spark >> logs/extract_full_spark.log 2>&1
echo "exit $? $(date)" >> logs/driver.log; date > work/DONE_full_spark
