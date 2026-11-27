#!/bin/bash
# C group: CT-rate -> (stream via Spark, no staging) -> nano5b /work/u3254574/Tony/weights
set -e
ssh -O check nano5b
CT=daikso@192.168.0.189
W=/work/u3254574/Tony/weights
ssh -o BatchMode=yes nano5b "mkdir -p $W/Dataset913_lung_nodules_ts $W/det5mm_old"
ssh $CT "tar -C /home/daikso/.totalsegmentator/nnunet/results -cf - Dataset913_lung_nodules" | ssh -o BatchMode=yes nano5b "tar -C $W/Dataset913_lung_nodules_ts -xf -"
echo D913_OK $(date)
ssh $CT "tar -C /media/daikso/Tony/CT-rate/owl18/det5mm/from_nano5 -cf - nnUNet_results model_new" | ssh -o BatchMode=yes nano5b "tar -C $W/det5mm_old -xf -"
echo DET5OLD_OK $(date)
ssh -o BatchMode=yes nano5b "cd $W && find . -name checkpoint_final.pth -exec md5sum {} \;" 
echo XFER_DONE
