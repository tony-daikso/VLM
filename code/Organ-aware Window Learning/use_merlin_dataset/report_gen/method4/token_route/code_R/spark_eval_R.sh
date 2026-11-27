#!/bin/bash
# R arms: val600 report evaluation ON SPARK, greedy only (same pipeline as spark_eval_W.sh: token_route_eval/code/eval_arm.sh,
# Qwen at 127.0.0.1:8003 = fallback container merlin-qwen-fp8-w). Pulls infer/val600/<ARM>/gen_val600_greedy.jsonl from
# nano5b, evaluates the arms concurrently, then compare.py (A+ baseline inside) / extra_ci.py with W1 (+ Z1).
# usage (Spark): bash spark_eval_R.sh R0 R1      (does not start / stop Qwen; exits if the endpoint is down)
set -uo pipefail
E=$HOME/Desktop/Tony/VLM/OWL/report_gen/m4/token_route_eval
PY=$HOME/Desktop/Tony/radar_env/bin/python
NW=/work/u3254574/Tony/VLM/OWL/report_gen/m4/token_route
cd $E
"$PY" -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8003/v1/models', timeout=10)" || { echo "Qwen endpoint down"; exit 3; }
for A in "$@"; do
  ssh nano5b "cat $NW/infer/val600/$A/gen_val600_greedy.jsonl" > gen/${A}_val600.jsonl || { echo "copy failed $A"; exit 1; }
  [ "$(wc -l < gen/${A}_val600.jsonl)" = 600 ] || { echo "gen $A not 600 rows"; exit 1; }
done
pids=()
for A in "$@"; do
  bash code/eval_arm.sh gen/${A}_val600.jsonl results/${A}_val600 > logs/eval_${A}.log 2>&1 &
  pids+=($!)
done
for p in "${pids[@]}"; do wait $p; done
NEW=(--new Z1=results/Z1_val600 --new W1=results/W1_val600)
CI=(--arm Z1=results/Z1_val600 --arm W1=results/W1_val600)
for A in "$@"; do NEW+=(--new $A=results/${A}_val600); CI+=(--arm $A=results/${A}_val600); done
"$PY" code/compare.py "${NEW[@]}" --out results/compare_R_val600.md > logs/compare_R.log 2>&1; echo "compare rc $?"
"$PY" code/extra_ci.py "${CI[@]}" > results/extra_ci_R_val600.md 2> logs/extra_ci_R.log; echo "extra_ci rc $?"
echo ALLDONE
