#!/bin/bash
# Two-step generation arms (T1 / T2 greedy + dec(tag_repair), oracle-list check O) val600 eval chain on Spark:
# two chains in parallel (jobs 32 each; endpoint max-num-seqs 64), waits for Qwen readiness.
E=~/Desktop/Tony/VLM/OWL/report_gen/m4/token_route_eval
for i in $(seq 1 90); do curl -sf 127.0.0.1:8003/v1/models >/dev/null && break; sleep 20; done
curl -sf 127.0.0.1:8003/v1/models >/dev/null || { echo QWEN_NOT_READY; exit 3; }
echo "qwen ready $(date)"
cd $E
( for a in T1dec T1 O; do bash code/eval_arm.sh gen/${a}_val600.jsonl results/${a}_val600; echo "$a rc $?"; done ) &
( for a in T2dec T2; do bash code/eval_arm.sh gen/${a}_val600.jsonl results/${a}_val600; echo "$a rc $?"; done ) &
wait
echo EVAL_DONE $(date)
