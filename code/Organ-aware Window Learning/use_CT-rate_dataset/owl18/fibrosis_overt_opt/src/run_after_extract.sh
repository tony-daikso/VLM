#!/bin/bash
# waits for the extraction pid, then runs the full-train OOF analyses (dev NOT touched here)
cd /media/daikso/Tony/CT-rate/owl18/fibrosis_overt_opt
P=/home/daikso/miniconda3/envs/radar/bin/python
PID=$(cat logs/extract_full.pid)
while kill -0 $PID 2>/dev/null; do sleep 60; done
nice -n 5 $P src/fo_model.py oof full > logs/oof_full.log 2>&1
nice -n 5 $P src/fo_extra.py full > logs/extra_full.log 2>&1
nice -n 5 $P src/fo_diag.py full > logs/diag_full.log 2>&1
nice -n 5 $P src/fo_supp_airway.py > logs/supp_airway.log 2>&1
date > logs/analysis_full.done
