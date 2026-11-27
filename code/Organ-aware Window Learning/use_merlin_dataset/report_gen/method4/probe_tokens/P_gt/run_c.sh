#!/bin/bash
# probe_tokens/P_gt step (c) on Spark: usage run_c.sh <stage dir> <out dir> <tag> [extra args]
W=~/Desktop/Tony/VLM/OWL/report_gen/m4/probe_tokens/P_gt
S=$1; O=$2; T=$3; shift 3
cd $W
bash code/nvlog.sh logs/nvsmi_$T.csv & NV=$!
PYTHONPATH=~/Desktop/Tony/pylib2 nice ~/Desktop/Tony/radar_env/bin/python code/extract_c.py --code $W/code --run $W/ckpt/P_gt_best \
  --store $S/store --prompts $S/prompts.jsonl --llm ~/Desktop/Tony/models/Lingshu-7B --out $O "$@" > logs/$T.log 2>&1 &
PY=$!
wait $PY; RC=$?
kill $NV
echo "exit $RC" >> logs/$T.log
