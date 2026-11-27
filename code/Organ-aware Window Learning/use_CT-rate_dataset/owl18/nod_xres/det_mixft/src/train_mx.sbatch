#!/bin/bash
#SBATCH -J mx_train
#SBATCH -A MST113181
#SBATCH -p normal
#SBATCH --gres=gpu:1
#SBATCH -c 12
#SBATCH -t 03:30:00
#SBATCH -o /work/u3254574/Tony/nod_xres/det_mixft/logs/slurm_%j.out
# det5mix full fine-tune = det5v2's train_c5.sbatch on Dataset953 (C5 + thin copies, 50/50): d913 fold_0 final (all weights
# incl. heads), nnUNetTrainer_D5FT unchanged (lr 1e-3 poly, no mirroring, 250 it/epoch, plans batch size), FIXED 175 epochs.
# Resumable: checkpoint_latest every 2 epochs; resubmitting continues; checkpoint_final -> nothing to do.
source /work/u3254574/Tony/nod_xres/det_mixft/src/env_mx.sh
gpu_log_start
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
if ! preflight; then gpu_log_end "det5mix 訓練：preflight 失敗，未訓練"; exit 1; fi
export nnUNet_n_proc_DA=10 nnUNet_compile=true D5_JOB_START=$T_JOB0 D5_NGPU=1 D5_MAX_EPOCHS=175 D5_MIN_EPOCHS=175 D5_DEADLINE=0 D5_SAVE_EVERY=2
date; $PY $D/src/s5_train_c5.py; RC=$?; date
gpu_log_end "det5mix 微調訓練 175 epoch（1×H100）rc=$RC"
echo ALLDONE rc=$RC
