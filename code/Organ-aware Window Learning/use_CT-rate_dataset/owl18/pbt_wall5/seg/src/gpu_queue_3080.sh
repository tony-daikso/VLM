#!/bin/bash
# pbt_wall5 seg: RTX 3080 GPU queue.  NEVER preempts: waits until (a) every pid given as argument has exited, (b) no
# fmts_frozen3080 / seg_lv / ae*_extract process is alive and (c) nvidia-smi shows no compute process for 10 consecutive minutes.
# Then: phase A = 3080 verification on the stage_verify overlap ids (seg/emb vs airway_emb_5mm seg5/emb5, VRAM calibration),
#       phase B = full stream run on lists/todo_5mm.txt (AE_MAXMVOX from the phase-A VRAM fit; bigger cases -> nano5 list).
# STOP: touch seg/STOP (the extractor finishes the current case and exits).  Progress: bash src/progress.sh
A=/media/daikso/Tony/CT-rate/owl18/pbt_wall5/seg
cd $A || exit 1
source ~/miniconda3/etc/profile.d/conda.sh && conda activate radar
echo $$ > logs/gpu_queue.pid
L=logs/gpu_queue.log
say() { echo "$(date '+%F %T') $*" >> $L; }
say "gpu_queue start; waiting for pids [$*] + GPU idle 10 min"
idle=0
while true; do
  [ -f STOP ] && { say "STOP before start"; exit 0; }
  busy=""
  for p in "$@"; do kill -0 $p 2>/dev/null && busy="pid$p"; done
  pgrep -f "fmts_frozen3080|seg_lv.py|ae5_extract|ae_extract|nenc_extract" > /dev/null && busy="$busy proc"
  n=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -c .)
  [ "$n" -gt 0 ] && busy="$busy apps$n"
  if [ -n "$busy" ]; then idle=0; else idle=$((idle + 1)); fi
  [ $((SECONDS % 1800)) -lt 60 ] && say "waiting: busy='$busy' idle=$idle min"
  [ $idle -ge 10 ] && break
  sleep 60
done
say "GPU free -> start"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=4 BLOSC_NTHREADS=2 AE_MODE=5mm
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,power.draw,temperature.gpu --format=csv,noheader,nounits -l 30 >> logs/gpu_3080.csv &
GL=$!
# ---- phase A: verification + VRAM calibration (AE_CH=2, no size cap)
if [ ! -f logs/DONE_v3080.json ]; then
  cat lists/verify_ids.txt lists/verify_ids2.txt > lists/verify_all.txt
  AE_CH=2 AE_STAGE=stage_verify AE_EMB=emb_verify AE_SEG=masks_verify python src/pbt5_extract.py --ids-file lists/verify_all.txt \
      --tag v3080 --io-workers 3 > logs/extract_v3080.log 2>&1
  say "phase A rc=$?"
fi
MAXM=$(python - <<'PY'
import csv, numpy as np
r = [d for d in csv.DictReader(open("logs/log_v3080.csv"))]
v = np.array([np.prod([int(x) for x in d["shape"].split("x")]) for d in r]) / 1e6
p = np.array([float(d["peak_gib"]) for d in r])
a, b = np.polyfit(v, p, 1)
m = (8.9 - b) / a          # 8.9 GiB allocated budget on the 10 GiB card (expandable segments)
print(f"{max(min(m, 80.0), 30.0):.1f}")
open("logs/maxmvox_fit.txt", "w").write(f"peak_gib = {a:.4f} * Mvox + {b:.3f} (n={len(v)}, AE_CH=2); budget 8.9 GiB -> AE_MAXMVOX {m:.1f}\n")
PY
)
say "AE_MAXMVOX=$MAXM ($(cat logs/maxmvox_fit.txt 2>/dev/null))"
# ---- phase B: full stream run (until logs/TRANSFER_DONE = prep finished and nothing new)
[ -f STOP ] || AE_CH=2 AE_MAXMVOX=$MAXM python src/pbt5_extract.py --ids-file lists/todo_5mm.txt --tag g3080 --io-workers 3 \
    --stream --max-idle 21600 >> logs/extract_g3080.log 2>&1
say "phase B rc=$?"
kill $GL 2>/dev/null
say "gpu_queue end"
