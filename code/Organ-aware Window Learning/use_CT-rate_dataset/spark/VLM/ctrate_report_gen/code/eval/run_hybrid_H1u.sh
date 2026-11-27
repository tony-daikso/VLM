#!/bin/bash
# 11-15: H1u = H1 + c4-positive cells re-extracted as uncertain (uncertain sentence deleted, template added). dev600
cd ~/Desktop/Tony/VLM/ctrate_report_gen
H=out/eval/results_m4/hybrid_c4
rm -f out/eval/done_H1u
python3 code/eval/evaluate_ctrate.py --targets out/targets_dev.jsonl --labels src/full_v6_merged.jsonl \
  --url http://127.0.0.1:8003/v1 --cache out/eval/cache/qwen_extract_cache_v6.jsonl --jobs 48 --ids out/dev600_ids.txt \
  --out-root $H --gen out/m4_hybrid/U_gt_owlradar_c4/H1u.jsonl --name H1u_U_gt_owlradar_c4add_unc_dev600 > out/eval/logs/hybrid_H1u.log 2>&1
python3 code/eval/evaluate_ctrate.py --summarize --out-root $H --summary-out $H/SUMMARY_hybrid.md \
  --names a_findings_dev600,b2_oracle_fibfix_dev600,c4_m1B_owlstackcal_dev600,m4_U_gt_owlradar_dev600,H1_U_gt_owlradar_c4add_dev600,H1u_U_gt_owlradar_c4add_unc_dev600,H2_U_gt_owlradar_c4adddel_dev600 \
  --title "方法四 U-gt（OWL＋RADAR）文字＋c4 判定強制一致（dev600；H1 只加、H1u 加＋uncertain 也補、H2 加＋刪）" > out/eval/logs/hybrid_summary2.log 2>&1
touch out/eval/done_H1u
