#!/bin/bash
# usage: runq.sh queue.txt lanes   (each line = opt6.py head args; finished runs are skipped by opt6.py)
cd ~/Desktop/Tony/VLM/ctrate_owl18/opt6
Q=$1; L=${2:-3}
grep -v '^#' "$Q" | grep . | xargs -P "$L" -I{} bash -c 'n=$(echo "{}" | awk "{print \$2}"); ~/miniconda3/envs/radar/bin/python opt6.py head {} > logs/$n.log 2>&1'
echo "QUEUE_DONE $Q $(date)" >> logs/queue.log
