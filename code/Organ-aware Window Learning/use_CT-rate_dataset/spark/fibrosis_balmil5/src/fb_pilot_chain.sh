#!/bin/bash
# step 2a: 1 seed full 5-fold CV, balanced (bal_s0) then the no-balance ablation (nobal_s0); evals on CPU (nice 10).
B=~/Desktop/Tony/fibrosis_balmil5; PY=~/Desktop/Tony/radar_env/bin/python; cd $B
src/fb_run.sh cv bal_s0 --draws 11000 --seed 0 || exit 1
OMP_NUM_THREADS=2 nice -n 10 $PY -W ignore src/fb_eval.py s0_bal --bal bal_s0 > logs/eval_s0_bal.out 2>&1 &
src/fb_run.sh cv nobal_s0 --draws 11000 --seed 0 --no_balance 1 || exit 1
wait
OMP_NUM_THREADS=2 nice -n 10 $PY -W ignore src/fb_eval.py s0 --bal bal_s0 --nobal nobal_s0 --write_scores > logs/eval_s0.out 2>&1
echo "$(date "+%F %T") pilot chain done" >> logs/queue.log
