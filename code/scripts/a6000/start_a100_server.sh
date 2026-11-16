#!/bin/bash
# Third vLLM server on the glows.ai A100-SXM4-80GB (driver 535 -> user-space cuda-compat 13.4, like the IGX).
# vLLM listens on the A100's localhost only; the IGX reaches it through an SSH tunnel
# (local port 8002 -> A100 127.0.0.1:8000). One-time install: a100_setup.sh.
#
#   ./start_a100_server.sh          # start server + tunnel
#   ./start_a100_server.sh stop     # stop both
A100="-p 27566 glows@tw-07.access.glows.ai"
# The glows.ai SSH gateway drops connections now and then, so the tunnel runs in a reconnect loop,
# tracked by a pid file (pgrep -f would also match any shell whose command line mentions the loop).
PIDFILE=/tmp/a100_tunnel.pid

stop_tunnel() {
    [ -f $PIDFILE ] && kill $(cat $PIDFILE) 2>/dev/null
    rm -f $PIDFILE
    pkill -f "ssh -N -L 8002:127.0.0.1:8000"
}

# "[v]llm serve" so pkill does not match the remote shell running this very command.
if [ "$1" = "stop" ]; then
    ssh $A100 'pkill -f "[v]llm serve"'
    stop_tunnel
    exit
fi

# Stop and start in separate ssh calls: the start command line itself contains "vllm serve".
ssh $A100 'pkill -f "[v]llm serve"; sleep 2'
ssh $A100 'export LD_LIBRARY_PATH=$HOME/tools/cuda-compat-13-4/usr/local/cuda-13.4/compat
export VLLM_USE_FLASHINFER_SAMPLER=0   # same sampler as the IGX
nohup $HOME/tools/vllm-env/bin/vllm serve $HOME/models/Qwen3.8-27B-FP8 \
    --served-model-name qwen \
    --host 127.0.0.1 --port 8000 \
    --max-model-len 8192 \
    --gpu-memory-utilization 0.92 \
    --max-num-seqs 128 \
    > $HOME/vllm_server.log 2>&1 &'

stop_tunnel
nohup bash -c "while true; do
    ssh -N -L 8002:127.0.0.1:8000 $A100 -o BatchMode=yes -o ServerAliveInterval=15 -o ServerAliveCountMax=3 -o ExitOnForwardFailure=yes
    sleep 5
done" > /dev/null 2>&1 &
echo $! > $PIDFILE
echo "A100 server starting; health: curl http://127.0.0.1:8002/health"
