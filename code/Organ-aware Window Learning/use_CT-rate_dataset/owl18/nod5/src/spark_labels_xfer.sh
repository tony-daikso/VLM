#!/bin/bash
# nod5 det5mm_ft (B group) driver on Spark:
#   1. push code + lists + Dataset952 json files to nano5b
#   2. on CT-rate: run labels-only rounds (thin answer -> C5 grid) until all batch1_5k ids have labels_c5 (C5 arrives
#      from A group; CT-rate half ETA 13:37), every 10 min, max 24 rounds
#   3. push labels_c5 to nano5b, verify the file count, write $R/logs/XFER_labels_DONE.json
# nano5b: ONLY through the existing Spark ControlMaster, fail-safe form (HostName 127.0.0.1 / Port 9 / BatchMode), 1 channel.
CT="ssh -o BatchMode=yes daikso@192.168.0.189"
SOCK=$HOME/.ssh/cm-u3254574@nano5.nchc.org.tw:22
NANO="ssh -S $SOCK -o HostName=127.0.0.1 -o Port=9 -o BatchMode=yes nano5b"
R=/work/u3254574/Tony/nod5/det5mm_ft
N5=/media/daikso/Tony/CT-rate/owl18/nod5
L=$N5/det5mm_ft
PY=/home/daikso/miniconda3/envs/radar/bin/python
say() { echo "[$(date '+%F %T')] $*"; }
nano_ok() { ssh -S $SOCK -o BatchMode=yes -O check nano5b >/dev/null 2>&1; }
push() {   # $1 = CT-rate dir, $2.. = relative paths; extracted under $R/<same relative paths>
  local base=$1; shift
  nano_ok || { say "nano5b master NOT running -> abort (report to coordinator)"; exit 2; }
  $CT "cd $base && tar cf - $*" | $NANO "mkdir -p $R && cd $R && tar xf -" || { say "push failed: $*"; exit 3; }
}
say "step 1: code / lists / dataset json"
push $N5 src/s2_build_c5.py src/s4_setup_c5.py src/s5_train_c5.py src/env_nano5b.sh src/pp_c5.sbatch src/smoke_c5.sbatch src/train_c5.sbatch src/b1_oldC_affine.py src/b3_verify_align.py
push $L lists/batch1_5k.csv lists/batch1_5k_ids.txt nnUNet_preprocessed/Dataset952_CTRATE5mmC5Nod/nnUNetResEncUNetLPlans.json nnUNet_preprocessed/Dataset952_CTRATE5mmC5Nod/dataset.json nnUNet_preprocessed/Dataset952_CTRATE5mmC5Nod/dataset_fingerprint.json
$NANO "cd $R && mkdir -p logs labels_c5 nnUNet_raw nnUNet_results && ls src lists nnUNet_preprocessed/Dataset952_CTRATE5mmC5Nod"
say "step 2: labels rounds on CT-rate"
while $CT "kill -0 2056616" 2>/dev/null; do sleep 60; done     # the first labels run started by hand (lab1)
for r in $(seq 1 24); do
  n=$($CT "ls $L/labels_c5 | grep -v tmp | grep -c 'npz\$'")
  say "labels_c5 present: $n / 5000"
  [ "$n" -ge 5000 ] && break
  $CT "cd $L && $PY $N5/src/s2_build_c5.py --ids-file lists/batch1_5k_ids.txt --workers 8 --labels-only --tag lab_r$r >> logs/labels_rounds.log 2>&1"
  n=$($CT "ls $L/labels_c5 | grep -v tmp | grep -c 'npz\$'")
  [ "$n" -ge 5000 ] && break
  sleep 600
done
say "step 3: push labels_c5 ($n files)"
push $L labels_c5
m=$($NANO "ls $R/labels_c5 | grep -v tmp | grep -c 'npz\$'")
say "nano5b labels_c5: $m"
$NANO "echo '{\"labels_c5_files\": $m, \"source_count\": $n, \"time\": \"$(date '+%F %T')\"}' > $R/logs/XFER_labels_DONE.json"
say "done"
