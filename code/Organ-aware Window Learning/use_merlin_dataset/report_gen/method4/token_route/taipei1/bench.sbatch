#!/bin/bash
#SBATCH -J m4tr_bench
#SBATCH -p p01
#SBATCH -x cnode2-001
#SBATCH --gres=gpu:h100:1
#SBATCH -c 16
#SBATCH -o /mnt/home/tony.tu/Tony/merlin_m4/logs/bench/slurm_%j.out
# 1-GPU (default) or NGPU=N benchmark of the first N training steps (default W1, N=20, 2x8 micro-batching, max-len 2816): nvidia-smi util every 10 s
# -> logs/bench/gpu_<job>.csv; prints mean util (and per-GPU mean/max memory) and step/s at the end. Weights go to runs/bench_<job> (deletable).
# usage: sbatch --export=ALL,ARM=W1,N=20 bench.sbatch      (N GPUs: sbatch --gres=gpu:h100:G --export=ALL,ARM=W1,N=20,NGPU=G bench.sbatch;
#        G must divide grad-accum (8 for W, 4 for Y1); prints util per GPU + mean, GPU-h = wall x G)
#               (ARM=W1 needs runs/Z1/best + data_W/plan_W1.jsonl;
#        ARM=Y1 benchmarks M2's model training instead, needs runs/S1/final)
mkdir -p /mnt/home/tony.tu/Tony/merlin_m4/logs/bench
source /mnt/home/tony.tu/Tony/merlin_m4/sbatch/env.sh
export GPU_LOG_INT=10
ARM=${ARM:-W1}; N=${N:-20}
require_gpus || exit 1
B=$LOGS/bench; mkdir -p $B
R=$RUNS/bench_${ARM}_${SLURM_JOB_ID}; mkdir -p $R
case $ARM in
  W1|W2)
    Z=Z${ARM#W}; INIT=$RUNS/$Z/best; PLAN=$W/data_W/plan_${ARM}.jsonl
    CODE=$W/code_W
    precheck $CODE/train_tr.py $PLAN $INIT/lora || exit 1
    ARGS="--stage 2 --arm $ARM --llm $MODEL --root $DATA --init $INIT --init-lora $INIT/lora --aux-weight 0.5 --aux-layers 14,27
      --aux-fx-other neg --tok-mode raw --max-len 2816 --micro-bs 2 --grad-accum 8 --num-workers $NW --no-cudnn-sdp --no-grad-ckpt
      --plan $PLAN --con-weight 0.5 --con-margin 1.0 --con-p 1.0 --lr 1e-4 --tok-lr 5e-5 --aux-lr 5e-4" ;;
  Y1)
    CODE=$W/code_Y1
    precheck $CODE/train_tr.py $RUNS/S1/final/unit_tokenizer.pt || exit 1
    ARGS="--stage 2 --arm Y1 --llm $MODEL --root $DATA --init $RUNS/S1/final --micro-bs 4 --grad-accum 4 --max-len 1664
      --aux-weight 0.5 --aux-layers 14,27 --aux-fx-other neg --target-prefix unitlist --num-workers $NW --no-cudnn-sdp --no-grad-ckpt" ;;
  *) echo "ARM must be W1|W2|Y1"; exit 1;;
esac
cd $CODE
gpu_log_start
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
echo "[bench] ARM=$ARM N=$N NGPU=$NGPU out=$R"
T0=$(date +%s)
timeout ${TLIM:-30m} $LAUNCH train_tr.py $ARGS --out $R --epochs 1 --max-steps $N --val-n 8 --log-every 5 > $B/bench_${ARM}_${SLURM_JOB_ID}.log 2>&1
RC=$?; T1=$(date +%s)
echo "[bench] rc $RC wall $((T1-T0)) s"; grep -E "step |peak|plan\]|init\]" $B/bench_${ARM}_${SLURM_JOB_ID}.log | tail -10
# util over the training window only (csv rows with timestamps are wall-clock; whole-job mean is what gpu_log_end reports)
kill $GPULOG_PID 2>/dev/null; wait $GPULOG_PID 2>/dev/null
awk -F', ' '{s[$2]+=$3; n[$2]++; if ($4>m[$2]) m[$2]=$4; t+=$3; c++} END {for (g in s) printf "[bench] GPU%s util %.1f%% (%d samples, 10 s), max mem %d MiB\n", g, s[g]/n[g], n[g], m[g]; if (c) printf "[bench] MEAN GPU util %.1f%% over %d GPUs\n", t/c, length(s)}' $LOGS/gpu_${SLURM_JOB_ID}.csv
# step/s from the log: steps done / training wall (includes model load + first steps, so it is a lower bound)
SD=$(grep -oE "step[ =]+[0-9]+" $B/bench_${ARM}_${SLURM_JOB_ID}.log | grep -oE "[0-9]+" | sort -n | tail -1)
awk -v s=${SD:-0} -v t=$((T1-T0)) 'BEGIN{ if (s>0) printf "[bench] last logged step %d, %.3f step/s (incl. load), %.2f s/step\n", s, s/t, t/s; else print "[bench] could not parse steps; see log" }'
gpu_log_end "m4 token_route bench $ARM $N steps, $NGPU GPU"
echo ALLDONE
