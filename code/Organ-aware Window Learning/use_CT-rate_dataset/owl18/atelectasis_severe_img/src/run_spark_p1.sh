#!/bin/bash
# Spark GB10: p1 config (same as nano5 fold-0 pilot) folds 1-4 sequentially, then the final model (E* = median best epoch of 5 folds), dev predicted once.
R=~/Desktop/Tony/atelectasis_severe_img; PY=~/Desktop/Tony/radar_env/bin/python
cd $R
nvidia-smi --query-gpu=timestamp,utilization.gpu --format=csv,noheader,nounits -l 30 > $R/logs/gpu_spark_p1.csv &
LOGPID=$!
for k in 1 2 3 4; do
  [ -f runs/p1/oof_f$k.csv ] && continue
  $PY src/b3d_train.py --root $R --mode cv --cfg p1 --folds $k --width 32 --epochs 16 --workers 6 || { kill $LOGPID; exit 1; }
done
E=$($PY -c "import json,numpy as np; print(int(np.median([json.load(open(\"runs/p1/hist_f%d.json\"%k))[\"best_epoch\"] for k in range(5)])))")
echo "final epochs $E"
$PY src/b3d_train.py --root $R --mode final --cfg p1 --width 32 --final_epochs $E --workers 6
kill $LOGPID
echo ALLDONE
