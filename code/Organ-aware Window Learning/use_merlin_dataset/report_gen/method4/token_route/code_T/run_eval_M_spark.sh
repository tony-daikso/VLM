#!/bin/bash
# Mixed-list arms (M1 / M2 greedy + dec(tag_repair)) val600 eval chain on Spark, same recipe as run_eval_T_spark.sh:
# two chains in parallel (jobs 32 each; endpoint max-num-seqs 64), waits for Qwen readiness; then compare.py + extra_ci.py
# with the T / Y1 arms (aggregates only).
E=~/Desktop/Tony/VLM/OWL/report_gen/m4/token_route_eval
for i in $(seq 1 90); do curl -sf 127.0.0.1:8003/v1/models >/dev/null && break; sleep 20; done
curl -sf 127.0.0.1:8003/v1/models >/dev/null || { echo QWEN_NOT_READY; exit 3; }
echo "qwen ready $(date)"
cd $E
( for a in M1dec M1; do bash code/eval_arm.sh gen/${a}_val600.jsonl results/${a}_val600; echo "$a rc $?"; done ) &
( for a in M2dec M2; do bash code/eval_arm.sh gen/${a}_val600.jsonl results/${a}_val600; echo "$a rc $?"; done ) &
wait
echo EVAL_DONE $(date)
PY=$HOME/Desktop/Tony/radar_env/bin/python
ARMS=(Y1=Y1 Y1dec=Y1dec T2=T2 T2dec=T2dec M1=M1 M1dec=M1dec M2=M2 M2dec=M2dec Y1oracle=O)
NEW=(); ARM=(); for s in "${ARMS[@]}"; do NEW+=(--new "${s%%=*}=results/${s#*=}_val600"); ARM+=(--arm "${s%%=*}=results/${s#*=}_val600"); done
nice -n 19 $PY code/compare.py "${NEW[@]}" --out results/compare_M_val600.md > logs/compare_M.out 2>&1; echo "compare rc $?"
nice -n 19 $PY code/extra_ci.py "${ARM[@]}" > results/extra_ci_M_val600.md 2> logs/extra_ci_M.err; echo "extra_ci rc $?"
echo ALL_DONE $(date)
