#!/bin/bash
# pbt_wall seg queue on the CT-rate RTX 3080: pilot first (PILOT_DONE.json), then the rest of train+dev.
# Resumable: done = masks/lv117/<vol>.nii.gz exists. Failed cases are retried on the next pass (max 3 fails per case).
# Pause: touch /media/daikso/Tony/CT-rate/owl18/pbt_wall/seg/STOP  (drains in-flight cases, then exits; rm STOP + rerun to resume)
S=/media/daikso/Tony/CT-rate/owl18/pbt_wall/seg
cd $S
source ~/miniconda3/etc/profile.d/conda.sh; conda activate radar
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,power.draw,temperature.gpu --format=csv -l 30 >> logs/gpu.csv 2>&1 &
LOGGER=$!
trap 'kill $LOGGER 2>/dev/null' EXIT
echo $$ > logs/run_queue.pid
for pass in 1 2 3; do
  [ -f STOP ] && { echo "$(date '+%F %T') STOP present, exit"; break; }
  echo "$(date '+%F %T') pass $pass start"
  python src/seg_lv.py --ids lists/queue_3080.txt --pilot lists/pilot.txt --prep ${PREP:-5} --post 2 --tag pass$pass
  rc=$?
  echo "$(date '+%F %T') pass $pass rc=$rc"
  [ -f logs/DONE_pass$pass.json ] && python - <<PY && break
import json,sys
d=json.load(open("logs/DONE_pass$pass.json")); sys.exit(0 if d["failed"]==0 else 1)
PY
done
n=$(ls ../masks/lv117 | grep -c '^train_.*\.nii\.gz$')
echo "$(date '+%F %T') queue end: $n masks"
[ -f STOP ] || echo "{\"finished\": \"$(date '+%F %T')\", \"n_masks\": $n, \"n_queue\": $(wc -l < lists/queue_3080.txt)}" > logs/QUEUE_END.json
kill $LOGGER 2>/dev/null
