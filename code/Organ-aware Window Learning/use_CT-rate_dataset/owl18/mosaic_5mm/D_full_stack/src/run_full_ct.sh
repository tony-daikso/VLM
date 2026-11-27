#!/bin/bash
# D stage full extraction, CT-rate part: 10,636 train+dev ids with local vol5 (redo_bin / rerun excluded -> Spark). CPU only,
# nice 10, OMP 2, owl18/hdd.lock flock. Resumable (seeded with the B_hetero subset rows, identical code).
cd /media/daikso/Tony/CT-rate/owl18/mosaic_5mm/D_full_stack
A=/media/daikso/Tony/CT-rate/owl18/all5mm
OMP_NUM_THREADS=2 nice -n 10 ~/miniconda3/envs/radar/bin/python -W ignore -B src/mh5_extract.py --ids-file work/ids_full_ct.txt --out work/feat_full_ct.jsonl --mask-dir $A/features/masks --vol-dirs $A/vol5 --a5-src $A/src --workers 4 --lock /media/daikso/Tony/CT-rate/owl18/hdd.lock --host ctrate >> logs/extract_full_ct.log 2>&1
echo "exit $? $(date)" >> logs/driver.log; date > work/DONE_full_ct
