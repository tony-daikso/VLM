#!/bin/bash
# 11-14: method-1 fibrotic template fix (out/method1_v2) -> dev600 b2 / c2; full dev (2,384) a and b2. Resumable (cache).
cd ~/Desktop/Tony/VLM/ctrate_report_gen
C="python3 code/eval/evaluate_ctrate.py --targets out/targets_dev.jsonl --labels src/full_v6_merged.jsonl \
   --url http://127.0.0.1:8003/v1 --cache out/eval/cache/qwen_extract_cache_v6.jsonl"
R6=out/eval/results; RF=out/eval/results_full_dev
mkdir -p out/eval/logs $RF; rm -f out/eval/done_fibfix; date +%s > out/eval/start_fibfix
( $C --ids out/dev600_ids.txt --out-root $R6 --jobs 21 --gen out/method1_v2/oracle_dev.jsonl --name b2_oracle_fibfix_dev600 \
     --alt-text-field text_filler > out/eval/logs/b2.log 2>&1
  $C --out-root $RF --jobs 32 --gen out/method1_v2/oracle_dev.jsonl --name b2_oracle_fibfix_full_dev \
     --alt-text-field text_filler > out/eval/logs/b2_full.log 2>&1 ) &
( $C --ids out/dev600_ids.txt --out-root $R6 --jobs 21 --gen out/method1_v2/m1B_dev_organgate.jsonl \
     --name c2_m1B_organgate_fibfix_dev600 --alt-text-field text_filler --decision-field decisions > out/eval/logs/c2.log 2>&1 ) &
( $C --out-root $RF --jobs 32 --gen out/targets_dev.jsonl --gen-field findings --name a_findings_full_dev \
     > out/eval/logs/a_full.log 2>&1 ) &
wait
python3 code/eval/evaluate_ctrate.py --summarize --out-root $R6 --names a_findings_dev600,b_oracle_dev600,b2_oracle_fibfix_dev600,c_m1B_organgate_dev600,c2_m1B_organgate_fibfix_dev600 > out/eval/logs/summary2.log 2>&1
python3 code/eval/evaluate_ctrate.py --summarize --out-root $RF --names a_findings_full_dev,b2_oracle_fibfix_full_dev >> out/eval/logs/summary2.log 2>&1
date +%s > out/eval/end_fibfix; touch out/eval/done_fibfix
