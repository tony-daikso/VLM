#!/bin/bash
cd ~/Desktop/Tony/VLM/ctrate_disease18/v6
date +%s > v6_start
python3 run_disease18.py --version v2 --prompt prompt_CT-rate_v6.md --reports ../reports_ctrate.json --ids v6_ids_spark.txt --out pilot500_v6_spark.jsonl --url http://127.0.0.1:8003/v1 --jobs 32 > pilot500_v6_spark.log 2>&1
date +%s > v6_end; touch v6_done
