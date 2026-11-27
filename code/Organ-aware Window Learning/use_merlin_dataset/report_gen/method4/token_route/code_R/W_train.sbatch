#!/bin/bash
#SBATCH -J m4tr_W
#SBATCH -A MST113181
#SBATCH --gres=gpu:1
#SBATCH -c 12
#SBATCH -o /work/u3254574/Tony/VLM/OWL/report_gen/m4/token_route/logs/W/slurm_%j.out
# W arms ("force the model to read the OWL embeddings"): continue Z<k>/best (tokenizer + aux + LoRA) for 1 epoch of the
# build_qa_w.py plan (50% report-only with gt cue dropout 0.3, 50% + extras QA-only with NO cue line, answer-balanced),
# + image-contrastive margin loss on QA answers (shuffled-image pass, margin 1 nat, weight 0.5). Same model recipe as Z
# (raw tokenizer, aux 14/27 w0.5, --aux-fx-other neg, 2x8, no grad ckpt, --no-cudnn-sdp, max-len 2816); half the Z
# learning rates (LoRA 1e-4, tokenizer 5e-5, aux 5e-4) because the run continues a converged model.
# Everything in the foreground; the only wait is gpu_log_end's `wait $GPULOG_PID`.
# usage (RESUME=1 to continue after a timeout): sbatch -p dev -t 00:30:00 --exclude=hgpn05 --export=ALL,ARM=W1,BENCH=1 W_train.sbatch
#        sbatch -p dev -t 02:00:00 --exclude=hgpn05 --export=ALL,ARM=W1 W_train.sbatch
source /work/u3254574/Tony/VLM/OWL/report_gen/m4/token_route/sbatch/env.sh
CODE=$W/code_W; cd $CODE
: ${ARM:?ARM}
Z=Z${ARM#W}
PLAN=$W/data_W/plan_${ARM}.jsonl
[ -s $PLAN ] || { echo "missing $PLAN"; exit 1; }
INIT=$RUNS/$Z/best
R=$RUNS/${ARM}${BENCH:+_bench_$SLURM_JOB_ID}; mkdir -p $R $LOGS/W
CON_P=${CON_P:-1.0}
COMMON="--stage 2 --arm $ARM --llm $MODEL --root $DATA --init $INIT --init-lora $INIT/lora --aux-weight 0.5 --aux-layers 14,27
  --aux-fx-other neg --tok-mode raw --max-len 2816 --micro-bs 2 --grad-accum 8 --num-workers 8 --no-cudnn-sdp --no-grad-ckpt
  --plan $PLAN --con-weight 0.5 --con-margin 1.0 --con-p $CON_P --lr 1e-4 --tok-lr 5e-5 --aux-lr 5e-4"
gpu_log_start
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
echo "[cfg] ARM=$ARM init=$INIT plan=$PLAN CON_P=$CON_P BENCH=${BENCH:-0} out=$R"
if [ -n "$BENCH" ]; then
  timeout 25m $PY train_tr.py $COMMON --out $R --epochs 1 --max-steps 20 --val-n 8 --log-every 5 > $LOGS/W/bench_${ARM}_${SLURM_JOB_ID}.log 2>&1
  echo "[bench] rc $?"; grep -E "step |peak|plan\]|init\]" $LOGS/W/bench_${ARM}_${SLURM_JOB_ID}.log | tail -10
  gpu_log_end "m4 token_route W bench: $ARM 20 steps 2x8 max-len 2816, plan + contrastive p $CON_P"
  exit 0
fi
echo "[train] start $(date)"
# resumable: full state in $R/ckpt every 100 steps; RESUME=1 continues a run that hit the dev 2 h limit
timeout ${TLIM:-115m} nice -n 10 $PY train_tr.py $COMMON --out $R --epochs 1 --ckpt-every 100 ${RESUME:+--resume} > $LOGS/W/train_${ARM}_${SLURM_JOB_ID}.log 2>&1
RC=$?; echo "[train] rc $RC $(date)"; tail -3 $LOGS/W/train_${ARM}_${SLURM_JOB_ID}.log
gpu_log_end "m4 token_route W: $ARM train rc $RC (1 epoch plan $(basename $PLAN), init $Z/best, contrastive p $CON_P)"
echo ALLDONE
