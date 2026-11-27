#!/bin/bash
#SBATCH -J m4tr_Y1
#SBATCH -A MST113181
#SBATCH -p normal
#SBATCH --gres=gpu:1
#SBATCH -c 12
#SBATCH -t 02:00:00
#SBATCH -o /work/u3254574/Tony/VLM/OWL/report_gen/m4/token_route/logs/slurm_%j.out
# Arm Y1 training on 1 H100: code_Y1/train_Y1.sh (= X2 hyperparameters: from runs/S1/final, 2 epochs, LoRA lr 2e-4,
# tok 1e-4, aux 1e-3, aux heads 14/27 x 0.5, --aux-fx-other neg, 4 x 4 = batch 16, --no-cudnn-sdp --no-grad-ckpt,
# 8 workers) + --target-prefix unitlist. Output runs/Y1/. Refuses to start if runs/Y1/final exists. Test never read.
source /work/u3254574/Tony/VLM/OWL/report_gen/m4/token_route/sbatch/env.sh
CODE=$W/code_Y1; export PY
cd $CODE
precheck || exit 1
[ -f $RUNS/Y1/final/manifest.json ] && { echo "runs/Y1/final exists -> nothing to do"; exit 0; }
gpu_log_start
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
mkdir -p $LOGS/Y1
MICRO_BS=4 GRAD_ACCUM=4 bash train_Y1.sh $DATA $RUNS $MODEL --num-workers 8 --no-cudnn-sdp --no-grad-ckpt \
  > $LOGS/Y1/train_${SLURM_JOB_ID}.log 2>&1 &
P=$!; wait $P; RC=$?; echo "Y1 train rc $RC"; tail -5 $LOGS/Y1/train_${SLURM_JOB_ID}.log
gpu_log_end "m4 token_route Y1 train (X2 + unit list first), rc $RC"
echo ALLDONE
