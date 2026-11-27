#!/bin/bash
# full chain (CT-rate, only if the pilot gate passed): 5-fold cv on all train (both hosts) + final (all train, E* = median best
# epoch) + dev predicted once + eval.  Config = pilot config; --draws scaled 6000 x 21.4k/11.8k ~= 11000 (as F_MIL full).
B=/media/daikso/Tony/CT-rate/owl18/emphysema_balmil5; PY=/home/daikso/miniconda3/envs/radar/bin/python; cd $B
src/e_run.sh cv full --hosts spark,ct --draws 11000 --ram 2 || exit 1
src/e_run.sh final full --hosts spark,ct --draws 11000 --ram 2 || exit 1
nice -n 10 $PY -W ignore src/e_eval.py full --dev --write_scores > logs/eval_full.out 2>&1
echo "$(date '+%F %T') full chain done rc=$?" >> logs/queue.log
