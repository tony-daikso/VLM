#!/bin/bash
# CT-RATE disease18 prompt v6 on the Spark: shares the vLLM endpoint 127.0.0.1:8003 (container is never touched).
F=$HOME/Desktop/Tony/VLM/ctrate_disease18/full_v6
cd $HOME/Desktop/Tony/VLM/ctrate_disease18/v6 || exit 1
date +%s >> $F/start
python3 run_disease18.py --version v2 --prompt prompt_CT-rate_v6.md --reports ../reports_ctrate.json \
  --ids $F/full_ids_spark.txt --out $F/full_v6_spark.jsonl --url http://127.0.0.1:8003/v1 --jobs 32 \
  >> $F/full_v6_spark.log 2>&1
date +%s > $F/spark_client_exited
