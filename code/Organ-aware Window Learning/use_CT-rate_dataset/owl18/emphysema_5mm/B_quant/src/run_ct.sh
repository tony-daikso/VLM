#!/bin/bash
# CT-rate driver: local vol5 part1 (5,350), reads under owl18/hdd.lock. DONE marker on exit.
cd /media/daikso/Tony/CT-rate/owl18/emphysema_5mm/B_quant
A=/media/daikso/Tony/CT-rate/owl18/all5mm
nice -n 10 ~/miniconda3/envs/radar/bin/python -B src/eq5_extract.py --ids-file work/ids_ct_part1.txt --out work/feat_ct.jsonl --hist-dir work/hist --mask-dir $A/features/masks --vol-dirs $A/vol5 --a5-src $A/src --workers 4 --split work/split.csv --lock /media/daikso/Tony/CT-rate/owl18/hdd.lock --host ctrate > logs/extract_ct.log 2>&1
echo exit $? >> logs/driver.log
date > work/DONE_ct
