#!/bin/bash
# resume full-dev (a) alone with 63 jobs after b2_full finished (cache), then both summaries
cd ~/Desktop/Tony/VLM/ctrate_report_gen
rm -f out/eval/done_fibfix2
python3 code/eval/evaluate_ctrate.py --targets out/targets_dev.jsonl --labels src/full_v6_merged.jsonl \
  --url http://127.0.0.1:8003/v1 --cache out/eval/cache/qwen_extract_cache_v6.jsonl --out-root out/eval/results_full_dev \
  --jobs 63 --gen out/targets_dev.jsonl --gen-field findings --name a_findings_full_dev > out/eval/logs/a_full2.log 2>&1
python3 code/eval/evaluate_ctrate.py --summarize --out-root out/eval/results --names a_findings_dev600,b_oracle_dev600,b2_oracle_fibfix_dev600,c_m1B_organgate_dev600,c2_m1B_organgate_fibfix_dev600 > out/eval/logs/summary3.log 2>&1
python3 code/eval/evaluate_ctrate.py --summarize --out-root out/eval/results_full_dev --names a_findings_full_dev,b2_oracle_fibfix_full_dev >> out/eval/logs/summary3.log 2>&1
date +%s > out/eval/end_fibfix2; touch out/eval/done_fibfix2
