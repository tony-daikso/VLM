#!/bin/bash
cd ~/Desktop/Tony/VLM/det5mm
echo "start $(date "+%F %T")" >> logs/s3.time
~/radar_env/bin/python src/s3_raw.py --ids-file ${1:-lists/batch1_5k_ids.txt} --workers 4 --wait >> logs/s3.log 2>&1
echo "end $(date "+%F %T") rc $? du $(du -sh nnUNet_raw | cut -f1)" >> logs/s3.time
