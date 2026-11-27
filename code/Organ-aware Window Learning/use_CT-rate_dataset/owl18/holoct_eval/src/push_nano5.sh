#!/bin/bash
# Copy data_dev5mm (2,384 NIfTI + manifest.csv + dev_labels.csv + README.md, 47 GB) to nano5 over the EXISTING nano5b ControlMaster.
# Never logs in: exits if the master is absent (the user must re-open it with password + OTP).
set -euo pipefail
ssh -O check nano5b || { echo "nano5b ControlMaster missing - not attempting login"; exit 1; }
ssh -o BatchMode=yes nano5b "mkdir -p /work/u3254574/Tony/holoct/data_dev5mm"
nice -n 10 rsync -a --partial --info=progress2 -e "ssh -o BatchMode=yes" \
  /media/daikso/Tony/CT-rate/owl18/holoct_eval/data_dev5mm/ nano5b:/work/u3254574/Tony/holoct/data_dev5mm/
ssh -o BatchMode=yes nano5b "ls /work/u3254574/Tony/holoct/data_dev5mm/*.nii.gz | wc -l; du -sh /work/u3254574/Tony/holoct/data_dev5mm"
