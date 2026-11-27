#!/bin/bash
# cell 3 (+ 5 mm reproduction check) on the CT-rate RTX 3080, zero NT: fib5 full_c1_5mm fold<k>.pt (read-only) predict their
# held-out fold on thin patches and on 5 mm patches. Disk-read (~11 bags/s => ~35 min per resolution). Run after the thin
# patches + ids_pair_ok.txt exist. Writes fib_xres/model/runs/xinfer_5mm_c1/.
cd /media/daikso/Tony/CT-rate/owl18/fib_xres/model
PY=/home/daikso/miniconda3/envs/radar/bin/python
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader
$PY src/fx_train.py --mode xinfer --root $PWD --cfg xinfer_5mm_c1 --dir5 /media/daikso/Tony/CT-rate/owl18/fib5/work/patches \
  --dirthin $PWD/work/patches_thin --xinfer_run /media/daikso/Tony/CT-rate/owl18/fib5/runs/full_c1_5mm --xres thin,5mm \
  --io_threads 8 > logs/xinfer_5mm_3080.log 2>&1
echo "xinfer rc=$? $(date '+%F %T')" >> logs/chain.log
