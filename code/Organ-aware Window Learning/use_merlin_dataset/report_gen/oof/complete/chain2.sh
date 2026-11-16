#!/bin/bash
cd ~/Desktop/Tony/VLM/OWL/report_gen/oof/complete; P=~/miniconda3/envs/radar/bin/python
while kill -0 3442852 2>/dev/null; do sleep 30; done
echo units_done $(date +%T)
$P complete_units.py check > units_check.log 2>&1
$P complete_scores.py osteo; echo osteo_done $(date +%T)
$P complete_scores.py biliary; echo biliary_done $(date +%T)
nice -n 19 $P complete_scores.py assemble > assemble.log 2>&1; echo assemble_done $(date +%T)
