#!/bin/bash
#SBATCH -J m4tr_M2tr
#SBATCH -p p01
#SBATCH -x cnode2-001
#SBATCH --gres=gpu:h100:1
#SBATCH -c 16
#SBATCH -o /mnt/home/tony.tu/Tony/merlin_m4/logs/M/slurm_%j.out
# M2 has no training of its own: it is the Y1 model (X2 recipe from runs/S1/final, 2 epochs, "unit list first" target) generating
# after a mixed "Abnormal units:" list. This script trains Y1 (= nano5b Y1_train.sbatch). Skip it if runs/Y1/best is copied over.
# Needs runs/S1/final (stage 1). Multi-GPU: NGPU=N dividing GRAD_ACCUM=4 (1/2/4).
# usage: sbatch M2_train.sbatch    (N GPUs: sbatch --gres=gpu:h100:N --export=ALL,NGPU=N M2_train.sbatch)
mkdir -p /mnt/home/tony.tu/Tony/merlin_m4/logs/M /mnt/home/tony.tu/Tony/merlin_m4/logs/Y1
source /mnt/home/tony.tu/Tony/merlin_m4/sbatch/env.sh
require_gpus || exit 1
CODE=$W/code_Y1; export PY
cd $CODE
precheck $CODE/train_Y1.sh $RUNS/S1/final/unit_tokenizer.pt || exit 1
[ -f $RUNS/Y1/final/manifest.json ] && { echo "runs/Y1/final exists -> nothing to do"; exit 0; }
export PY="$LAUNCH"                        # train_Y1.sh runs ${PY} train_tr.py (torchrun when NGPU>1)
gpu_log_start
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
MICRO_BS=4 GRAD_ACCUM=4 bash train_Y1.sh $DATA $RUNS $MODEL --num-workers $NW --no-cudnn-sdp --no-grad-ckpt \
  > $LOGS/Y1/train_${SLURM_JOB_ID}.log 2>&1
RC=$?; echo "Y1 train rc $RC"; tail -5 $LOGS/Y1/train_${SLURM_JOB_ID}.log
gpu_log_end "m4 token_route Y1 train (for M2), rc $RC"
echo ALLDONE
