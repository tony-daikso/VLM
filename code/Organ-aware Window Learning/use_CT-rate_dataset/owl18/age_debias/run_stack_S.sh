#!/bin/bash
cd ~/Desktop/Tony/VLM/ctrate_owl18/age_debias
PY=../venv_xgb/bin/python
export OMP_NUM_THREADS=2
$PY ad_stack.py --level S --device cuda --part 0/2 > logs/stack_S_p0.log 2>&1 &
$PY ad_stack.py --level S --device cuda --part 1/2 > logs/stack_S_p1.log 2>&1 &
wait
echo STACK_S_DONE
