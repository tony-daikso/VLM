#!/bin/bash
# CT-rate driver: subset ids whose vol5 is local on CT-rate (1,619; core first). CPU, nice 10, OMP 2, hdd.lock flock. Resumable.
cd /media/daikso/Tony/CT-rate/owl18/mosaic_5mm/B_hetero
A=/media/daikso/Tony/CT-rate/owl18/all5mm
OMP_NUM_THREADS=2 nice -n 10 ~/miniconda3/envs/radar/bin/python -W ignore -B src/mh5_extract.py --ids-file work/ids_ct.txt --out work/feat_ct.jsonl --mask-dir $A/features/masks --vol-dirs $A/vol5 --a5-src $A/src --workers 4 --lock /media/daikso/Tony/CT-rate/owl18/hdd.lock --host ctrate >> logs/extract_ct.log 2>&1
echo "exit $? $(date)" >> logs/driver.log; date > work/DONE_ct
