#!/bin/bash
# fib_xres/model thin chain on CT-rate CPU: (1) thin MIL patches (critical path for the nano5b jobs), (2) thin quant features.
# Stop: touch logs/STOP_extract (workers return STOP; in-flight cases finish). Resumable (existing outputs are skipped).
cd /media/daikso/Tony/CT-rate/owl18/fib_xres/model
PY=/home/daikso/miniconda3/envs/radar/bin/python
export FX_ROOT=$PWD
echo "$(date "+%F %T") patches start" >> logs/chain.log
$PY src/fx_thin_extract.py extract lists/ids_train_thin.txt 8 --quant 0 >> logs/thin_extract.out 2>&1
echo "$(date "+%F %T") patches end rc=$?" >> logs/chain.log
[ -f logs/STOP_extract ] && { echo "STOP found, not starting quant" >> logs/chain.log; exit 0; }
$PY src/build_pair_list.py >> logs/chain.log 2>&1
echo "$(date "+%F %T") quant start" >> logs/chain.log
$PY src/fx_thin_extract.py extract lists/ids_train_thin.txt 10 --quant 1 >> logs/thin_quant.out 2>&1
echo "$(date "+%F %T") quant end rc=$?" >> logs/chain.log
