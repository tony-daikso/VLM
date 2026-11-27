#!/bin/bash
cd ~/Desktop/Tony/VLM/ctrate_report_gen
for k in c1_pleuroparenchymal c2_fibrotic_scarring c3_fibrotic_bands; do
python3 code/eval/evaluate_ctrate.py --ids out/eval/fibfix/ids_test.txt --targets out/targets_dev.jsonl \
  --labels src/full_v6_merged.jsonl --out-root out/eval/fibfix/results --cache out/eval/cache/qwen_extract_cache_v6.jsonl \
  --url http://127.0.0.1:8003/v1 --jobs 21 --gen out/eval/fibfix/test_$k.jsonl --name $k > out/eval/fibfix/$k.log 2>&1 &
done
wait; touch out/eval/fibfix/done
