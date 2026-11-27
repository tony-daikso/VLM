#!/bin/bash
# 11-14: c3 = method-1 1B with method1_v2 templates + RADAR stack Platt-calibrated scores (thresholds t_f1 from train OOF only)
cd ~/Desktop/Tony/VLM/ctrate_report_gen
C="python3 code/eval/evaluate_ctrate.py --targets out/targets_dev.jsonl --labels src/full_v6_merged.jsonl \
   --url http://127.0.0.1:8003/v1 --cache out/eval/cache/qwen_extract_cache_v6.jsonl --jobs 63 \
   --gen out/method1_v2_stackcal/m1B_dev_stackcal.jsonl --alt-text-field text_filler --decision-field decisions"
rm -f out/eval/done_c3; date +%s > out/eval/start_c3
$C --ids out/dev600_ids.txt --out-root out/eval/results --name c3_m1B_stackcal_dev600 > out/eval/logs/c3.log 2>&1
$C --out-root out/eval/results_full_dev --name c3_m1B_stackcal_full_dev > out/eval/logs/c3_full.log 2>&1
python3 code/eval/evaluate_ctrate.py --summarize --out-root out/eval/results --names a_findings_dev600,b_oracle_dev600,b2_oracle_fibfix_dev600,c_m1B_organgate_dev600,c2_m1B_organgate_fibfix_dev600,c3_m1B_stackcal_dev600 --title "CT-RATE 報告生成基準評估（dev600；b／c＝修正前樣板，b2／c2＝纖維化樣板句修正後，c3＝修正後樣板＋RADAR 堆疊校正分數）" > out/eval/logs/summary4.log 2>&1
python3 code/eval/evaluate_ctrate.py --summarize --out-root out/eval/results_full_dev --names a_findings_full_dev,b2_oracle_fibfix_full_dev,c3_m1B_stackcal_full_dev --title "CT-RATE 報告生成基準評估（全 dev 2,384 例；b2＝纖維化樣板句修正後，c3＝修正後樣板＋RADAR 堆疊校正分數）" >> out/eval/logs/summary4.log 2>&1
date +%s > out/eval/end_c3; touch out/eval/done_c3
