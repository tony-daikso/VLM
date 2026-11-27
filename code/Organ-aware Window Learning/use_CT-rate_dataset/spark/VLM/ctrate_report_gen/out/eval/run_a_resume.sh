#!/bin/bash
# resume system a (original Findings) alone with 63 jobs after b / c finished; then summary
cd ~/Desktop/Tony/VLM/ctrate_report_gen
rm -f out/eval/done
python3 code/eval/evaluate_ctrate.py --ids out/dev600_ids.txt --targets out/targets_dev.jsonl \
  --labels src/full_v6_merged.jsonl --out-root out/eval/results --url http://127.0.0.1:8003/v1 --jobs 63 \
  --gen out/targets_dev.jsonl --gen-field findings --name a_findings_dev600 > out/eval/logs/a2.log 2>&1
python3 code/eval/evaluate_ctrate.py --summarize --out-root out/eval/results \
  --names a_findings_dev600,b_oracle_dev600,c_m1B_organgate_dev600 > out/eval/logs/summary.log 2>&1
date +%s > out/eval/end; touch out/eval/done
