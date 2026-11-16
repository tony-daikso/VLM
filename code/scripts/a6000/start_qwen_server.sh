#!/bin/bash
# Qwen3.8-27B Q8_0 on A6000 via llama.cpp (built with CUDA 12.2 sbsa, see tools/llama.cpp/build).
# 8 parallel slots x 8k context each.
TONY=/home/advantech/Desktop/Tony
exec $TONY/tools/llama.cpp/build/bin/llama-server \
    -m $TONY/models/Qwen3.8-27B-Q8_0.gguf \
    -ngl 99 -fa on \
    -c 65536 --parallel 8 \
    --host 127.0.0.1 --port 8080 \
    "$@"
