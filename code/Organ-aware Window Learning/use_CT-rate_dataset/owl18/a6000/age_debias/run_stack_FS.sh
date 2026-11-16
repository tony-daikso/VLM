#!/bin/bash
cd ~/Desktop/Tony/VLM/ctrate_owl18/age_debias
PY=../venv_xgb/bin/python
export OMP_NUM_THREADS=2
SW=selected/F_$($PY -c "import json;print(json.load(open(\"select_F.json\"))[\"recommended\"][\"family\"])").npz
echo swap $SW
$PY ad_stack.py --level FS --swap $SW --device cuda --part 0/2 > logs/stack_FS_p0.log 2>&1 &
$PY ad_stack.py --level FS --swap $SW --device cuda --part 1/2 > logs/stack_FS_p1.log 2>&1 &
wait
echo STACK_FS_DONE
