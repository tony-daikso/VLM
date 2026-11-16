#!/bin/bash
# ctrate18 copy of start_vllm_server.sh (11-13): max-model-len 16384, max-num-seqs 32, prefix caching (same as the L40S runs).
# Qwen3.8-27B-FP8 on A6000 via vLLM, without touching the system driver (535):
# CUDA 13.4 forward-compat libs extracted into tools/cuda-compat-13-4 (user space only).
TONY=/home/advantech/Desktop/Tony
# FlashInfer's sampler JIT-compiles with the system nvcc 12.2, which is too old -> use vLLM's own sampler.
export VLLM_USE_FLASHINFER_SAMPLER=0
export LD_LIBRARY_PATH=$TONY/tools/cuda-compat-13-4/usr/local/cuda-13.4/compat${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
exec $TONY/tools/vllm-env/bin/vllm serve $TONY/models/Qwen3.8-27B-FP8 \
    --served-model-name qwen \
    --host 127.0.0.1 --port 8000 \
    --max-model-len 16384 \
    --gpu-memory-utilization 0.92 \
    --max-num-seqs 32 --enable-prefix-caching \
    "$@"
