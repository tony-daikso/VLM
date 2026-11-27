#!/bin/bash
# 等 embedding 完成 → 依序跑 10 個 head 設定的 5-fold CV（每個都經 run_gpu.sh 記 GPU 使用率）→ OOF 選擇。
E=/media/daikso/Tony/CT-rate/owl18/septal_5mm/E_MIL
while [ ! -f $E/emb/DONE ]; do sleep 30; done
for T in "$@"; do
  ENC=${T%_*}; VAR=${T#*_}
  [ -f $E/scores/oof_$T.csv ] && continue
  $E/src/run_gpu.sh cv_$T $E/src/emil_train.py cv $ENC $VAR
done
echo "chain done $(date '+%F %T')" >> $E/logs/chain.txt
