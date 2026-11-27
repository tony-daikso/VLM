#!/bin/bash
export OWL_ROOT=$HOME/Desktop/Tony/VLM/ctrate_owl18_v61 OPT6_ROOT=$HOME/Desktop/Tony/VLM/ctrate_owl18_v61
cd $OPT6_ROOT/opt6
Q=$1; L=${2:-3}
grep -v "^#" "$Q" | grep . | xargs -P "$L" -I{} bash -c 'n=$(echo "{}" | awk "{print \$2}"); ~/miniconda3/envs/radar/bin/python opt6.py head {} > logs/$n.log 2>&1'
echo "QUEUE_DONE $Q $(date)" >> logs/queue.log
