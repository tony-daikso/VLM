#!/bin/bash
#SBATCH -J n5ft_train
#SBATCH -A MST113181
#SBATCH -p normal
#SBATCH --gres=gpu:1
#SBATCH -c 12
#SBATCH -t 03:30:00
#SBATCH -o /work/u3254574/Tony/nod5/det5mm_ft/logs/slurm_%j.out
# full fine-tune: Dataset913 fold_0 (all weights incl. heads) -> Dataset952 (C5 5 mm input), lr 1e-3 poly, no mirroring,
# FIXED 175 epochs (comparable with the last det5mm run), 1x H100. GPU work only (data preprocessed on CT-rate).
# Resumable: checkpoint_latest every 2 epochs; resubmitting the same script continues; checkpoint_final -> nothing to do.
source /work/u3254574/Tony/nod5/det5mm_ft/src/env_nano5b.sh
gpu_log_start
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
if ! preflight; then gpu_log_end "訓練：preflight 失敗，未訓練"; exit 1; fi
export nnUNet_n_proc_DA=10 nnUNet_compile=true D5_JOB_START=$T_JOB0 D5_NGPU=1 D5_MAX_EPOCHS=175 D5_MIN_EPOCHS=175 D5_DEADLINE=0 D5_SAVE_EVERY=2
date; $PY $D/src/s5_train_c5.py; RC=$?; date
gpu_log_end "微調訓練 175 epoch（1×H100）rc=$RC"
echo ALLDONE rc=$RC
