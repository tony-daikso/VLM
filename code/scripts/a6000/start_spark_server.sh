#!/bin/bash
# Second vLLM server on the DGX Spark (GB10), same model / settings as the IGX one.
# vLLM listens on the Spark's localhost only; the IGX reaches it through an SSH tunnel
# (local port 8001 -> spark 127.0.0.1:8000), so report text never crosses the LAN unencrypted.
#
#   ./start_spark_server.sh          # start container + tunnel (FP8, same weights as the IGX)
#   MODEL=Qwen3.8-27B-NVFP4 ./start_spark_server.sh   # nvidia ModelOpt NVFP4 (MLP) + FP8 (attention)
#   ./start_spark_server.sh stop     # stop both
SPARK=daikso_spark@192.168.0.95
NAME=qwen-fp8
MODEL=${MODEL:-Qwen3.8-27B-FP8}

if [ "$1" = "stop" ]; then
    ssh $SPARK "docker rm -f $NAME"
    pkill -f "ssh -fN -L 8001:127.0.0.1:8000 $SPARK"
    exit
fi

ssh $SPARK "docker rm -f $NAME >/dev/null 2>&1; docker run -d --name $NAME --gpus all --ipc=host \
    -p 127.0.0.1:8000:8000 \
    -v /home/daikso_spark/models:/models \
    -v /home/daikso_spark/.cache/vllm-docker:/root/.cache \
    vllm/vllm-openai:latest \
    --model /models/$MODEL \
    --served-model-name qwen \
    --max-model-len 8192 \
    --gpu-memory-utilization 0.80 \
    --max-num-seqs 128"

# Tunnel: IGX localhost:8001 -> Spark localhost:8000
pgrep -f "ssh -fN -L 8001:127.0.0.1:8000 $SPARK" >/dev/null || \
    ssh -fN -L 8001:127.0.0.1:8000 $SPARK -o ServerAliveInterval=30 -o ExitOnForwardFailure=yes
echo "spark server starting; health: curl http://127.0.0.1:8001/health"
