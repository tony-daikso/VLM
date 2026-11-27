#!/bin/bash
# 11-13 CT-RATE disease18 prompt v6 on the Spark, second stint: shares vLLM 127.0.0.1:8003 (container never touched).
# List full_ids_spark2.txt -> full_v6_spark2.jsonl, two passes (second retries HTTP failures). Resumable. No timed stop.
F=$HOME/Desktop/Tony/VLM/ctrate_disease18/full_v6
cd $HOME/Desktop/Tony/VLM/ctrate_disease18/v6 || exit 1
rm -f $F/done_spark2
date +%s >> $F/start_spark2
run() {
  python3 run_disease18.py --version v2 --prompt prompt_CT-rate_v6.md --reports ../reports_ctrate.json \
    --ids $F/full_ids_spark2.txt --out $F/full_v6_spark2.jsonl --url http://127.0.0.1:8003/v1 --jobs 32 \
    >> $F/full_v6_spark2.log 2>&1
}
run
echo "== second pass (ids that failed in the first) ==" >> $F/full_v6_spark2.log
run
date +%s > $F/end_spark2
touch $F/done_spark2
