#!/bin/bash
cd /media/daikso/Tony/CT-rate/owl18/bronchiectasis_mil5
export BX_ROOT=$PWD A5_DIR=/media/daikso/Tony/CT-rate/owl18/all5mm BX_TESTLOCKED=/media/daikso/Tony/CT-rate/owl18/ids_test_locked.txt OMP_NUM_THREADS=1
PY=~/miniconda3/envs/radar/bin/python
for L in "$@"; do $PY -B src/bx_extract.py work/$L.txt ${BX_NW:-6}; done
