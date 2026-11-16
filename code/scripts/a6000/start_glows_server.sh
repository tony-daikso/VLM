#!/bin/bash
# vLLM on a glows.ai GPU box (driver 535 -> user-space cuda-compat 13.4). One-time install: glows_setup.sh.
# vLLM listens on the remote localhost only; the IGX reaches it through an SSH tunnel
# (local port <local_port> -> remote 127.0.0.1:8000) that reconnects when the glows gateway drops it.
#
#   ./start_glows_server.sh <ssh_port> <local_port> [max_num_seqs]        # start server + tunnel
#   ./start_glows_server.sh <ssh_port> <local_port> stop                  # stop both
#   FORCE_MARLIN=1 ./start_glows_server.sh ...   # Ada/Hopper: use the same FP8 Marlin kernel as the A6000/A100
#
#   A100 : ./start_glows_server.sh 27566 8002
#   L40S : ./start_glows_server.sh 23368 8003
SSH_PORT=$1
LOCAL_PORT=$2
SEQS=${3:-128}
REMOTE="-p $SSH_PORT glows@tw-07.access.glows.ai"
PIDFILE=/tmp/glows_tunnel_$LOCAL_PORT.pid

stop_tunnel() {
    [ -f $PIDFILE ] && kill $(cat $PIDFILE) 2>/dev/null
    rm -f $PIDFILE
    pkill -f "ssh -N -L $LOCAL_PORT:127.0.0.1:8000"
}

# "[v]llm serve" so pkill does not match the remote shell running this very command.
if [ "$3" = "stop" ]; then
    ssh $REMOTE 'pkill -f "[v]llm serve"'
    stop_tunnel
    exit
fi

# Stop and start in separate ssh calls: the start command line itself contains "vllm serve".
ssh $REMOTE 'pkill -f "[v]llm serve"; sleep 2'
ssh $REMOTE "export LD_LIBRARY_PATH=\$HOME/tools/cuda-compat-13-4/usr/local/cuda-13.4/compat
export VLLM_USE_FLASHINFER_SAMPLER=0   # same sampler as the IGX
${FORCE_MARLIN:+export VLLM_TEST_FORCE_FP8_MARLIN=1}
nohup \$HOME/tools/vllm-env/bin/vllm serve \$HOME/models/Qwen3.8-27B-FP8 \
    --served-model-name qwen \
    --host 127.0.0.1 --port 8000 \
    --max-model-len 8192 \
    --gpu-memory-utilization 0.92 \
    --max-num-seqs $SEQS \
    > \$HOME/vllm_server.log 2>&1 &"

stop_tunnel
nohup bash -c "while true; do
    ssh -N -L $LOCAL_PORT:127.0.0.1:8000 $REMOTE -o BatchMode=yes -o ServerAliveInterval=15 -o ServerAliveCountMax=3 -o ExitOnForwardFailure=yes
    sleep 5
done" > /dev/null 2>&1 &
echo $! > $PIDFILE
echo "server starting; health: curl http://127.0.0.1:$LOCAL_PORT/health"
