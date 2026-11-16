#!/bin/bash
# One-time setup on a glows.ai GPU box (A100 / L40S; x86_64, driver 535, no sudo, no python3-dev).
# Everything goes under $HOME; nothing system-wide is touched.
#   scp -P <port> glows_setup.sh glows@tw-07.access.glows.ai: && ssh ... 'nohup bash glows_setup.sh > setup.log 2>&1 &'
set -e
cd ~
mkdir -p tools models

# 1. uv (standalone binary) -> uv-managed Python 3.12 (ships Python.h, which Triton's JIT needs)
#    -> venv -> vLLM (same version as the IGX)
(
  set -e
  curl -sSfL https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-unknown-linux-gnu.tar.gz \
      | tar xz -C tools --strip-components=1
  tools/uv python install 3.12
  tools/uv venv tools/vllm-env --python "$(tools/uv python find 3.12 --managed-python)"
  VIRTUAL_ENV=~/tools/vllm-env tools/uv pip install vllm==0.32.0
  echo "VLLM_INSTALL_DONE"
) > vllm_install.log 2>&1 &

# 2. CUDA 13.4 forward-compat libs (user space only), same trick as on the IGX
(
  set -e
  R=https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64
  F=$(curl -s $R/Packages.gz | gunzip | grep -A12 "^Package: cuda-compat-13-4$" | grep Filename | tail -1 | awk '{print $2}')
  curl -sSfL -o /tmp/compat.deb "$R/${F#./}"
  mkdir -p tools/cuda-compat-13-4 && dpkg -x /tmp/compat.deb tools/cuda-compat-13-4
  find tools/cuda-compat-13-4 -name libcuda.so.1
  echo "COMPAT_DONE"
) > compat.log 2>&1 &

# 3. Model weights from HF (each file resumable)
(
  set -e
  mkdir -p models/Qwen3.8-27B-FP8 && cd models/Qwen3.8-27B-FP8
  curl -s https://huggingface.co/api/models/Qwen/Qwen3.8-27B-FP8/tree/main \
      | python3 -c "import sys,json;print('\n'.join(f['path'] for f in json.load(sys.stdin) if f['type']=='file'))" > files.txt
  xargs -P 8 -I{} curl -sSfL -C - --retry 5 -o {} https://huggingface.co/Qwen/Qwen3.8-27B-FP8/resolve/main/{} < files.txt
  echo "MODEL_DONE $(du -sb . | cut -f1)"
) > model.log 2>&1 &

wait
echo "ALL_DONE"
