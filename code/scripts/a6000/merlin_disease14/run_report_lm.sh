#!/bin/bash
cd ~/Desktop/Tony/VLM/merlin_disease14
export LD_LIBRARY_PATH=$HOME/Desktop/Tony/tools/cuda-compat-13-4/usr/local/cuda-13.4/compat
exec ~/Desktop/Tony/tools/vllm-env/bin/python -u train_report_lm.py --model ~/Desktop/Tony/models/Qwen3-1.7B --data report_sft --out report_lm "$@"
