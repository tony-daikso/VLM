#!/bin/bash
# round 2: after the round-1 CT-rate pack (DONE_pack_ct.json) finishes, pack the remaining pilot CT-rate cases into r2/crop5
source /media/daikso/Tony/CT-rate/owl18/d117_5mm_full/src/env_ct.sh
until [ -e $F/logs/DONE_pack_ct.json ]; do sleep 60; done
mkdir -p $F/r2/logs; cd $SRC
F_OUT=$F/r2 nice $PY -B f_pack.py --ids-file $F/lists/${1:-r2_pilot_ct.txt} --workers 3 --tag ${2:-pack_r2_ct}
