#!/bin/bash
# Spark driver (restart 11-24 ~17:00): remote CT-rate part2 only (local 13,168 finished 16:25). Resumable. DONE marker on exit 0.
cd $HOME/Desktop/Tony/emphysema_5mm/B_quant
PY=$HOME/Desktop/Tony/radar_env/bin/python; A=$HOME/Desktop/Tony/all5mm
nice -n 10 $PY -B src/eq5_extract.py --ids-file work/ids_ct_part2.txt --out work/feat_spark_remote.jsonl --hist-dir work/hist --mask-dir /media/daikso/Tony/CT-rate/owl18/all5mm/features/masks --vol-dirs none --a5-src $A/src --workers 4 --split work/split.csv --host spark_remote --remote daikso@192.168.0.189 --remote-list work/ct_vol5_files.txt >> logs/extract_spark_remote.log 2>&1
rc=$?; echo "remote exit $rc $(date)" >> logs/driver.log
[ $rc -eq 0 ] && date > work/DONE_spark
