#!/bin/bash
# 5 mm opt6 heads missing from all5mm U5 (choice_v1 extras: atelectasis, emphysema, nodule, bronchiectasis).
# Code = all5mm U5 opt6_u5.py (copied unchanged); inputs read-only from all5mm U5 data5mm (5 mm OWL emb matrix, 5 mm RADAR h5,
# v6 labels, report-derived aux, split); outputs only under redo5mm/opt6_5mm/runs.  GPU log: nvidia-smi -l 30.
R=$HOME/Desktop/Tony/redo5mm/opt6_5mm; D=$HOME/Desktop/Tony/all5mm/heads/U5_opt6/data5mm
PY=$HOME/Desktop/Tony/radar_env/bin/python
cd $R
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader,nounits -l 30 > logs/gpu_heads.csv &
GL=$!
export PY D R
grep -v "^#" queue.txt | grep . | xargs -P 3 -I{} bash -c 'n=$(echo "{}" | awk "{print \$2}"); $PY src/opt6_u5.py --emb_matrix $D/emb_matrix_5mm.npz --radar_h5 $D/radar_traindev.h5 --split $D/split_used.csv --labels $D/labels_traindev.csv --aux $D/opt6_aux_traindev.csv --out_dir $R/runs head {} > logs/head_$n.log 2>&1; echo "$n rc=$? $(date)" >> logs/heads_done.txt'
kill $GL
echo HEADS_ALL_DONE >> logs/heads_done.txt
