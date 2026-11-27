#!/bin/bash
# after the main CT-rate extraction: extract the 55 cohort cases whose vol5 is a legacy .nii.gz (v2 script = same code + .nii.gz path)
D=/media/daikso/Tony/CT-rate/owl18/fib5
until ls $D/logs/ | grep -q "extract_daikso.*_ids_ctrate.done"; do sleep 30; done
cd $D && ~/miniconda3/envs/radar/bin/python src/fib5_extract_v2.py extract work/ids_ctrate_nii.txt 6 > logs/extract_ctrate_nii.log 2>&1
touch $D/logs/CTRATE_ALL_DONE
