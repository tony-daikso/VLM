#!/bin/bash
# 11-13 CT-RATE disease18 prompt v6 on the A6000 (vLLM 127.0.0.1:8000, started by VLM/scripts/start_vllm_server_ctrate18.sh).
# List full_ids_a6000.txt -> full_v6_a6000.jsonl, two passes (second retries HTTP failures). Resumable.
F=$HOME/Desktop/Tony/VLM/ctrate_disease18/full_v6
cd $HOME/Desktop/Tony/VLM/ctrate_disease18/v6 || exit 1
rm -f $F/done_a6000
date +%s >> $F/start_a6000
run() {
  python3 run_disease18.py --version v2 --prompt prompt_CT-rate_v6.md --reports ../reports_ctrate.json \
    --ids $F/full_ids_a6000.txt --out $F/full_v6_a6000.jsonl --jobs 32 >> $F/full_v6_a6000.log 2>&1
}
run
echo "== second pass (ids that failed in the first) ==" >> $F/full_v6_a6000.log
run
date +%s > $F/end_a6000
touch $F/done_a6000
