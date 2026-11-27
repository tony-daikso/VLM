#!/bin/bash
cd /media/daikso/Tony/CT-rate/owl18/fib_xres/probe/src
PY=/home/daikso/miniconda3/envs/radar/bin/python
export PYTHONPATH=/media/daikso/Tony/CT-rate/owl18/all5mm/heads/U4_owl_probe/src
$PY xres_probe_fib.py train radar > ../logs/train_radar.log 2>&1 && $PY xres_probe_fib.py train owl > ../logs/train_owl.log 2>&1 && $PY xres_probe_fib.py eval > ../logs/eval.log 2>&1 && echo ALLDONE >> ../logs/eval.log
