#!/bin/bash
#SBATCH -J m4tr_R
#SBATCH -A MST113181
#SBATCH --gres=gpu:1
#SBATCH -c 12
#SBATCH -o /work/u3254574/Tony/VLM/OWL/report_gen/m4/token_route/logs/R/slurm_%j.out
# R arms ("報告逐字對比", report-token image-contrastive loss), 2026-11-27. Both continue runs/W1/best (tokenizer + aux +
# LoRA) for 1 epoch of the W1 plan (data_W/plan_W1.jsonl: 50% report-only gt cue dropout 0.3, 50% + extras QA-only no
# cue, answer-balanced) with W1's QA image-contrastive loss (margin 1 nat / answer, weight 0.5, 50% of QA rows), same
# model recipe and the W learning rates (LoRA 1e-4, tokenizer 5e-5, aux 5e-4). Sample order seed 20261127 (W1: 20261124).
#   R1: + report-token contrastive (tr_data_r.py): RCON_P of the report rows (default 0.5), donor = random train case
#       with a different report, both passes cue-free and measurement-free, diff-token mask (difflib on token ids),
#       margin 0.5 nat / token, weight 0.5, per-row mean.
#   R0: control, the same continued training without the report contrastive loss.
# Everything in the foreground; the only wait is gpu_log_end's `wait $GPULOG_PID`.
# usage (RESUME=1 to continue after the dev 2 h limit):
#   sbatch -p dev -t 00:30:00 --exclude=hgpn05 --export=ALL,ARM=R1,BENCH=1 R_train.sbatch
#   sbatch -p dev -t 02:00:00 --exclude=hgpn05 --export=ALL,ARM=R1 R_train.sbatch
source /work/u3254574/Tony/VLM/OWL/report_gen/m4/token_route/sbatch/env.sh
CODE=$W/code_R; cd $CODE
: ${ARM:?ARM}
PLAN=$W/data_W/plan_W1.jsonl
[ -s $PLAN ] || { echo "missing $PLAN"; exit 1; }
INIT=$RUNS/W1/best
R=$RUNS/${ARM}${BENCH:+_bench_$SLURM_JOB_ID}; mkdir -p $R $LOGS/R
RCON_P=${RCON_P:-0.5}
case $ARM in
  R1) RCON="--rcon-weight ${RCON_W:-0.5} --rcon-margin ${RCON_M:-0.5} --rcon-p $RCON_P";;
  R0) RCON="";;
  *) echo "ARM must be R1 or R0"; exit 1;;
esac
COMMON="--stage 2 --arm $ARM --llm $MODEL --root $DATA --init $INIT --init-lora $INIT/lora --aux-weight 0.5 --aux-layers 14,27
  --aux-fx-other neg --tok-mode raw --max-len 2816 --micro-bs 2 --grad-accum 8 --num-workers 8 --no-cudnn-sdp --no-grad-ckpt
  --plan $PLAN --con-weight 0.5 --con-margin 1.0 --con-p 0.5 --lr 1e-4 --tok-lr 5e-5 --aux-lr 5e-4 --seed 20261127 $RCON"
gpu_log_start
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
echo "[cfg] ARM=$ARM init=$INIT plan=$PLAN RCON='$RCON' BENCH=${BENCH:-0} out=$R"
if [ -n "$BENCH" ]; then
  timeout 25m $PY train_tr.py $COMMON --out $R --epochs 1 --max-steps ${BSTEPS:-20} --val-n 8 --log-every 5 > $LOGS/R/bench_${ARM}_${SLURM_JOB_ID}.log 2>&1
  echo "[bench] rc $?"; grep -E "step |peak|plan\]|rcon\]|init\]" $LOGS/R/bench_${ARM}_${SLURM_JOB_ID}.log | tail -12
  gpu_log_end "m4 token_route R bench: $ARM ${BSTEPS:-20} steps 2x8 max-len 2816, W1 plan + QA con p 0.5 ${RCON:++ report con p $RCON_P}"
  exit 0
fi
if [ -n "$RESUME" ] && [ -s $R/final/manifest.json ]; then echo "[train] $R/final exists: nothing to resume"; gpu_log_end "m4 token_route R: $ARM resume no-op (already finished)"; exit 0; fi
echo "[train] start $(date)"
# resumable: full state in $R/ckpt every 100 steps; RESUME=1 continues a run that hit the dev 2 h limit
timeout ${TLIM:-115m} nice -n 10 $PY train_tr.py $COMMON --out $R --epochs 1 --ckpt-every 100 ${RESUME:+--resume} > $LOGS/R/train_${ARM}_${SLURM_JOB_ID}.log 2>&1
RC=$?; echo "[train] rc $RC $(date)"; tail -3 $LOGS/R/train_${ARM}_${SLURM_JOB_ID}.log
gpu_log_end "m4 token_route R: $ARM train rc $RC${RESUME:+ (resume)} (1 epoch plan_W1, init W1/best${RCON:+, report con p $RCON_P})"
echo ALLDONE
