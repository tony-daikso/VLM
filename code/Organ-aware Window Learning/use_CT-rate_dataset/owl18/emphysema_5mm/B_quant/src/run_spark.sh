#!/bin/bash
# Spark driver: local vol5 (13,168) + remote CT-rate part2 (5,350, flock hdd.lock + cat). DONE marker when both exit.
cd $HOME/Desktop/Tony/emphysema_5mm/B_quant
PY=$HOME/Desktop/Tony/radar_env/bin/python; A=$HOME/Desktop/Tony/all5mm
nice -n 10 $PY -B src/eq5_extract.py --ids-file work/ids_spark_run.txt --out work/feat_spark.jsonl --hist-dir work/hist --mask-dir $HOME/Desktop/Tony/nod5/masks5 --vol-dirs $A/vol5_rerun,$A/vol5_redo,$A/vol5 --a5-src $A/src --workers 5 --split work/split.csv --host spark > logs/extract_spark_local.log 2>&1 &
P1=$!
nice -n 10 $PY -B src/eq5_extract.py --ids-file work/ids_ct_part2.txt --out work/feat_spark_remote.jsonl --hist-dir work/hist --mask-dir /media/daikso/Tony/CT-rate/owl18/all5mm/features/masks --vol-dirs none --a5-src $A/src --workers 2 --split work/split.csv --host spark_remote --remote daikso@192.168.0.189 --remote-list work/ct_vol5_files.txt > logs/extract_spark_remote.log 2>&1 &
P2=$!
wait $P1; echo local exit $? >> logs/driver.log
wait $P2; echo remote exit $? >> logs/driver.log
date > work/DONE_spark
