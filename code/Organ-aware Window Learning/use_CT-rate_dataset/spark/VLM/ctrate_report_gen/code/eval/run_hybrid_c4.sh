#!/bin/bash
# 11-15: method-4 U-gt text + c4 decisions forced to agree (H1 add only, H2 add+delete), dev600. Resumable (cache).
cd ~/Desktop/Tony/VLM/ctrate_report_gen
H=out/eval/results_m4/hybrid_c4
C="python3 code/eval/evaluate_ctrate.py --targets out/targets_dev.jsonl --labels src/full_v6_merged.jsonl \
   --url http://127.0.0.1:8003/v1 --cache out/eval/cache/qwen_extract_cache_v6.jsonl --jobs 48 --ids out/dev600_ids.txt --out-root $H"
rm -f out/eval/done_hybrid; date +%s > out/eval/start_hybrid
$C --gen out/m4_hybrid/U_gt_owlradar_c4/H1.jsonl --name H1_U_gt_owlradar_c4add_dev600 > out/eval/logs/hybrid_H1.log 2>&1
$C --gen out/m4_hybrid/U_gt_owlradar_c4/H2.jsonl --name H2_U_gt_owlradar_c4adddel_dev600 > out/eval/logs/hybrid_H2.log 2>&1
python3 code/eval/evaluate_ctrate.py --summarize --out-root $H --summary-out $H/SUMMARY_hybrid.md \
  --names a_findings_dev600,b2_oracle_fibfix_dev600,c4_m1B_owlstackcal_dev600,m4_U_gt_owlradar_dev600,H1_U_gt_owlradar_c4add_dev600,H2_U_gt_owlradar_c4adddel_dev600 \
  --title "方法四 U-gt（OWL＋RADAR）文字＋c4 判定強制一致（dev600）" > out/eval/logs/hybrid_summary.log 2>&1
date +%s > out/eval/end_hybrid; touch out/eval/done_hybrid
