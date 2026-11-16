#!/bin/bash
# CT-RATE report_gen baselines on dev600 (Spark, merlin-qwen-fp8 on :8003). Resumable: rerun = only uncached texts.
#   a_findings   original Findings re-extracted (Impression = (none)) -> "Findings only" ceiling
#   b_oracle     method-1 templates from the v6 truth (oracle_dev.jsonl)
#   c_m1B        method-1B templates from organ_gate t_f1 decisions (m1B_dev_organgate.jsonl, provisional scores)
cd ~/Desktop/Tony/VLM/ctrate_report_gen
J=${JOBS:-22}
E="python3 code/eval/evaluate_ctrate.py --ids out/dev600_ids.txt --targets out/targets_dev.jsonl \
   --labels src/full_v6_merged.jsonl --out-root out/eval/results --url http://127.0.0.1:8003/v1 --jobs $J"
mkdir -p out/eval/logs
rm -f out/eval/done
date +%s > out/eval/start
$E --gen out/targets_dev.jsonl --gen-field findings --name a_findings_dev600 > out/eval/logs/a.log 2>&1 &
$E --gen out/method1/oracle_dev.jsonl --name b_oracle_dev600 --alt-text-field text_filler > out/eval/logs/b.log 2>&1 &
$E --gen out/method1/m1B_dev_organgate.jsonl --name c_m1B_organgate_dev600 --alt-text-field text_filler \
   --decision-field decisions > out/eval/logs/c.log 2>&1 &
wait
python3 code/eval/evaluate_ctrate.py --summarize --out-root out/eval/results \
   --names a_findings_dev600,b_oracle_dev600,c_m1B_organgate_dev600 > out/eval/logs/summary.log 2>&1
date +%s > out/eval/end
touch out/eval/done
