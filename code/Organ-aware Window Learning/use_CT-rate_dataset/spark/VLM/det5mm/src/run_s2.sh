#!/bin/bash
# step 2 (GPU): thin-slice Dataset913 answers for batch 1. Resumable: just rerun.
while [ ! -f logs/S1_DONE ]; do sleep 30; done
cd ~/Desktop/Tony/VLM/det5mm
echo "start $(date "+%F %T")" >> logs/s2.time
~/radar_env/bin/python src/s2_labels.py --ids-file ${1:-lists/batch1_5k_ids.txt} --tag s2 --workers 6 --post-workers 3 >> logs/s2.log 2>&1
echo "end $(date "+%F %T") rc $? du $(du -sh labels15 | cut -f1)" >> logs/s2.time
