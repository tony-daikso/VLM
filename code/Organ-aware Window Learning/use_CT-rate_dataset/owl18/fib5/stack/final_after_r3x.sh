#!/bin/bash
# wait for r3x CHAIN_DONE -> final 5-input stack (MIL full_c1_5mm + r3x R3/R2): OOF, then dev ONCE; plus MIL-alone dev eval
R=/media/daikso/Tony/CT-rate/owl18/fib5; PY=/home/daikso/miniconda3/envs/radar/bin/python; L=$R/logs/final_stack.log
cd $R
until grep -q "CHAIN_DONE\|CHAIN_STOP" r3x/logs/chain.txt 2>/dev/null; do sleep 300; done
grep -q CHAIN_STOP r3x/logs/chain.txt && { echo "FINAL_STOP r3x chain stopped $(date)" >> $L; exit 1; }
[ -d r3x/R3 ] && [ -d r3x/R2 ] || { echo "FINAL_STOP r3x/R3 or R2 missing $(date)" >> $L; exit 1; }
A="--mil-oof runs/full_c1_5mm/oof.csv --mil-dev runs/full_c1_5mm/dev.csv --r3-dir r3x/R3 --r2-dir r3x/R2 --out stack/final_5mm"
$PY stack/fib5_stack.py oof $A >> $L 2>&1 || { echo "FINAL_STOP stack oof failed $(date)" >> $L; exit 1; }
echo "STACK_OOF_DONE $(date)" >> $L
$PY stack/fib5_stack.py dev $A >> $L 2>&1 || { echo "FINAL_STOP stack dev failed $(date)" >> $L; exit 1; }
$PY src/fib5_eval.py dev full_c1_5mm > logs/eval_dev_full_c1_5mm.log 2>&1 || echo "WARN mil dev eval failed" >> $L
echo "FINAL_ALL_DONE $(date)" >> $L
