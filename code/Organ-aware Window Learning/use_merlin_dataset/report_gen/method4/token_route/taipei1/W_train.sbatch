#!/bin/bash
#SBATCH -J m4tr_W
#SBATCH -p p01
#SBATCH -x cnode2-001
#SBATCH --gres=gpu:h100:1
#SBATCH -c 16
#SBATCH -o /mnt/home/tony.tu/Tony/merlin_m4/logs/W/slurm_%j.out
# W1 training: continue runs/Z1/best (tokenizer + aux + LoRA) for 1 epoch of data_W/plan_W1.jsonl (50% report-only with gt
# cue dropout 0.3, 50% QA-only without cue line + image-contrastive margin loss). Recipe identical to nano5b W_train.sbatch.
# No time limit on p01; ckpt every 100 steps, RESUME=1 continues. Multi-GPU: NGPU=N (torchrun, see MULTIGPU.md).
# usage: sbatch --export=ALL,ARM=W1 W_train.sbatch   (N GPUs: sbatch --gres=gpu:h100:N --export=ALL,ARM=W1,NGPU=N,... ; N | 8)
#             (ARM=W2 needs runs/Z2/best + plan_W2.jsonl; TLIM=115m optional)
mkdir -p /mnt/home/tony.tu/Tony/merlin_m4/logs/W
source /mnt/home/tony.tu/Tony/merlin_m4/sbatch/env.sh
require_gpus || exit 1
CODE=$W/code_W; cd $CODE
: ${ARM:?ARM}
Z=Z${ARM#W}
PLAN=$W/data_W/plan_${ARM}.jsonl
INIT=$RUNS/$Z/best
precheck $CODE/train_tr.py $PLAN $INIT/lora || exit 1
R=$RUNS/${ARM}; mkdir -p $R $LOGS/W
CON_P=${CON_P:-1.0}
COMMON="--stage 2 --arm $ARM --llm $MODEL --root $DATA --init $INIT --init-lora $INIT/lora --aux-weight 0.5 --aux-layers 14,27
  --aux-fx-other neg --tok-mode raw --max-len 2816 --micro-bs 2 --grad-accum 8 --num-workers $NW --no-cudnn-sdp --no-grad-ckpt
  --plan $PLAN --con-weight 0.5 --con-margin 1.0 --con-p $CON_P --lr 1e-4 --tok-lr 5e-5 --aux-lr 5e-4"
gpu_log_start
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
echo "[cfg] NGPU=$NGPU ARM=$ARM init=$INIT plan=$PLAN CON_P=$CON_P out=$R"
echo "[train] start $(date)"
${TLIM:+timeout $TLIM} nice -n 10 $LAUNCH train_tr.py $COMMON --out $R --epochs 1 --ckpt-every 100 ${RESUME:+--resume} > $LOGS/W/train_${ARM}_${SLURM_JOB_ID}.log 2>&1
RC=$?; echo "[train] rc $RC $(date)"; tail -3 $LOGS/W/train_${ARM}_${SLURM_JOB_ID}.log
gpu_log_end "m4 token_route W: $ARM train rc $RC (1 epoch $(basename $PLAN), init $Z/best, contrastive p $CON_P)"
echo ALLDONE
