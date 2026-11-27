#!/bin/bash
# usage: [WAIT=<file>] [SC_DIR=..] [ALLOW_PARTIAL=1] chain.sh <stage> <ENC_VAR> ...  — runs lo_train.py per tag via run_gpu.sh (logs GPU util)
E=$HOME/Desktop/Tony/lung_opacity_5mm/E_MIL
STAGE=$1; shift
[ -n "$WAIT" ] && while [ ! -f "$WAIT" ]; do sleep 30; done
SCD=${SC_DIR:-$E/scores}
for T in "$@"; do
  ENC=${T%%_*}; VAR=${T#*_}
  [ "$STAGE" = cv ] && [ -f $SCD/oof_$T.csv ] && continue
  $E/src/run_gpu.sh ${STAGE}_${T}${SC_DIR:+_partial} $E/src/lo_train.py $STAGE $ENC $VAR
done
echo "chain $STAGE done $(date '+%F %T') $*" >> $E/logs/chain.txt
