#!/bin/bash
# Z arms: val600 report evaluation ON SPARK (same pipeline as Y2: token_route_eval/code/eval_arm.sh, Qwen3.8-27B-FP8
# merlin-qwen-fp8 127.0.0.1:8003). Pulls gen files from nano5b (infer/val600/<ARM>/gen_val600_{greedy,dec}.jsonl),
# evaluates up to 2 arms concurrently, then compare.py / extra_ci.py with X2 / Y2 (+ A+ baseline inside compare.py).
# usage (Spark): bash spark_eval_Z.sh Z1 Z2      (does not start / stop Qwen; exits if the endpoint is down)
set -uo pipefail
E=$HOME/Desktop/Tony/VLM/OWL/report_gen/m4/token_route_eval
PY=$HOME/Desktop/Tony/radar_env/bin/python
NW=/work/u3254574/Tony/VLM/OWL/report_gen/m4/token_route
cd $E
"$PY" -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8003/v1/models', timeout=10)" || { echo "Qwen endpoint down"; exit 3; }
pids=()
for A in "$@"; do
  for D in greedy dec; do
    N=$A; [ $D = dec ] && N=${A}dec
    ssh nano5b "cat $NW/infer/val600/$A/gen_val600_$D.jsonl" > gen/${N}_val600.jsonl || { echo "copy failed $A $D"; exit 1; }
    [ "$(wc -l < gen/${N}_val600.jsonl)" = 600 ] || { echo "gen $N not 600 rows"; exit 1; }
  done
done
for A in "$@"; do
  ( for N in $A ${A}dec; do bash code/eval_arm.sh gen/${N}_val600.jsonl results/${N}_val600; done ) &
  pids+=($!)
done
for p in "${pids[@]}"; do wait $p; done
NEW=(--new X2=results/X2_val600 --new X2_ng8=results/X2_ng8r_val600 --new Y2=results/Y2_val600 --new Y2dec=results/Y2dec_val600)
CI=(--arm X2=results/X2_val600 --arm Y2=results/Y2_val600 --arm Y2dec=results/Y2dec_val600)
for A in "$@"; do NEW+=(--new $A=results/${A}_val600 --new ${A}dec=results/${A}dec_val600); CI+=(--arm $A=results/${A}_val600 --arm ${A}dec=results/${A}dec_val600); done
"$PY" code/compare.py "${NEW[@]}" --out results/compare_Z_val600.md > logs/compare_Z.log 2>&1; echo "compare rc $?"
"$PY" code/extra_ci.py "${CI[@]}" > results/extra_ci_Z_val600.md 2> logs/extra_ci_Z.log; echo "extra_ci rc $?"
echo ALLDONE
