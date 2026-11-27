#!/bin/bash
# 11-14: c4 = method-1 1B with method1_v2 templates + OWL+RADAR stack (stack_radar5_owl3) Platt-calibrated scores (thresholds t_f1 from train OOF only)
cd ~/Desktop/Tony/VLM/ctrate_report_gen
C="python3 code/eval/evaluate_ctrate.py --targets out/targets_dev.jsonl --labels src/full_v6_merged.jsonl \
   --url http://127.0.0.1:8003/v1 --cache out/eval/cache/qwen_extract_cache_v6.jsonl --jobs 63 \
   --gen out/method1_v2_owlstackcal/m1B_dev_owlstackcal.jsonl --alt-text-field text_filler --decision-field decisions"
rm -f out/eval/done_c4; date +%s > out/eval/start_c4
$C --ids out/dev600_ids.txt --out-root out/eval/results --name c4_m1B_owlstackcal_dev600 > out/eval/logs/c4.log 2>&1
$C --out-root out/eval/results_full_dev --name c4_m1B_owlstackcal_full_dev > out/eval/logs/c4_full.log 2>&1
python3 code/eval/evaluate_ctrate.py --summarize --out-root out/eval/results --names a_findings_dev600,b_oracle_dev600,b2_oracle_fibfix_dev600,c_m1B_organgate_dev600,c2_m1B_organgate_fibfix_dev600,c3_m1B_stackcal_dev600,c4_m1B_owlstackcal_dev600 --title "CT-RATE 報告生成基準評估（dev600；b／c＝修正前樣板，b2／c2＝纖維化樣板句修正後，c3＝修正後樣板＋RADAR 堆疊校正分數，c4＝修正後樣板＋OWL＋RADAR 堆疊校正分數）" > out/eval/logs/summary5.log 2>&1
python3 code/eval/evaluate_ctrate.py --summarize --out-root out/eval/results_full_dev --names a_findings_full_dev,b2_oracle_fibfix_full_dev,c3_m1B_stackcal_full_dev,c4_m1B_owlstackcal_full_dev --title "CT-RATE 報告生成基準評估（全 dev 2,384 例；b2＝纖維化樣板句修正後，c3＝修正後樣板＋RADAR 堆疊校正分數，c4＝修正後樣板＋OWL＋RADAR 堆疊校正分數）" >> out/eval/logs/summary5.log 2>&1
date +%s > out/eval/end_c4; touch out/eval/done_c4
