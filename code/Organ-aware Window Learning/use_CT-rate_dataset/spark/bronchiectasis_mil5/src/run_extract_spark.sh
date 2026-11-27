#!/bin/bash
cd ~/Desktop/Tony/bronchiectasis_mil5
export BX_ROOT=$PWD A5_DIR=$HOME/Desktop/Tony/all5mm BX_MASKS=$PWD/masks5 BX_TESTLOCKED=$PWD/work/ids_test_locked.txt OMP_NUM_THREADS=1
PY=~/Desktop/Tony/radar_env/bin/python
for L in "$@"; do $PY -B src/bx_extract.py work/$L.txt ${BX_NW:-10}; done
