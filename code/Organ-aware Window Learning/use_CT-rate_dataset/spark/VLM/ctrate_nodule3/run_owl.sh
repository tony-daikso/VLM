#!/bin/bash
# nodule3: OWL E2 multi-window concat, unit z-score, mean + MIL max, then per-head select-agg (existing owl_probe.py)
N=~/Desktop/Tony/VLM/ctrate_nodule3; PY=~/Desktop/Tony/radar_env/bin/python
export OWL_ROOT=$N/root
cd $N/root/owl_probe
$PY owl_probe.py probe --exp E2 --agg mean --std unit --tag full > $N/logs/owl_E2_mean.log 2>&1 &
p1=$!
$PY owl_probe.py probe --exp E2 --agg max --std unit --tag full > $N/logs/owl_E2_max.log 2>&1 &
p2=$!
wait $p1; wait $p2
$PY owl_probe.py select-agg --exp E2 --std unit --tag full > $N/logs/owl_E2_sel.log 2>&1
touch $N/logs/OWL_DONE
