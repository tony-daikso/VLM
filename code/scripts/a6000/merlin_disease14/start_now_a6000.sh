#!/bin/bash
# A6000: wait for the knee after_s3.sh queue (w0.7 MIL training + Kaggle submit) to finish,
# then serve Qwen with the existing launcher and label reports from the END of the list
# (the L40S works from the front; stop both when they meet).
cd ~/Desktop/Tony/VLM/merlin_disease14
log() { echo "[$(date '+%m-%d %H:%M')] $*"; }
log "started manually (knee GPU work done)"
setsid nohup bash ~/Desktop/Tony/VLM/scripts/start_vllm_server.sh > logs/vllm.log 2>&1 < /dev/null &
until curl -sf -o /dev/null http://127.0.0.1:8000/health; do sleep 10; done
log "vllm ready"
~/Desktop/Tony/tools/vllm-env/bin/python run_disease14.py --reports reports.json --meta metadata.csv \
  --ids all_ids_rev.txt --jobs 32 --max-tokens 4000 --out labels_a6000.jsonl
log "labels done"
