#!/bin/bash
# Spark -> CT-rate direct incremental sync of H_trunk masks/logs every 120 s while inference runs; final sync + MASKS_READY after.
H=$HOME/Desktop/Tony/hiatal_hernia_5mm/H_trunk
DST=daikso@192.168.0.189:/media/daikso/Tony/CT-rate/owl18/hiatal_hernia_5mm/H_trunk/
cd $H
sync1() { rsync -a --exclude='*.part.nii.gz' masks logs src pilot_cases.csv $DST; }
while [ ! -f logs/infer_exit.txt ]; do sync1; echo "sync $(date -Is) $(ls masks | grep -vc part)" >> logs/sync.log; sleep 120; done
sync1
N=$(ls masks/*.nii.gz | grep -vc part)
echo "n_masks=$N $(date -Is)" > MASKS_READY
rsync -a MASKS_READY $DST
echo "final sync $(date -Is) n=$N" >> logs/sync.log
