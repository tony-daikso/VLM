#!/bin/bash
# (11-07) disk guard: delete gs6/delay/raw15/<id>.nii.gz once gs6/delay/seg/<id>.nii.gz exists and is >1 min old
# (raw15 is only read by gs6_seg_cg.py; the main run kept no raw15 either). Ends when the seg process is gone.
cd ~/Desktop/Tony/VLM/OWL/cg10k_nc/gs6/delay
while :; do
  find seg -name "*.nii.gz" -mmin +1 -printf "%f\n" | while read f; do [ -f raw15/$f ] && rm -f raw15/$f; done
  pgrep -f "[g]s6_seg_cg.py" > /dev/null || break
  sleep 60
done; echo "REAPER_DONE $(date +%T) raw15 left $(ls raw15 | grep -c nii.gz)"
