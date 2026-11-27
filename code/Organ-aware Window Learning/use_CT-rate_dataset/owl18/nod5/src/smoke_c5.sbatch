#!/bin/bash
#SBATCH -J n5ft_smoke
#SBATCH -A MST113181
#SBATCH -p normal
#SBATCH --gres=gpu:1
#SBATCH -c 12
#SBATCH -t 00:25:00
#SBATCH -o /work/u3254574/Tony/nod5/det5mm_ft/logs/slurm_%j.out
# smoke test (GPU work only, data already preprocessed on CT-rate): preflight, load ALL 913 weights, 3 epochs of the real
# Dataset952 fine-tune into a separate results dir; nvidia-smi every 5 s (utilization = column 3). No CPU preprocessing here.
export NOD5_RESULTS=/work/u3254574/Tony/nod5/det5mm_ft/smoke/nnUNet_results
source /work/u3254574/Tony/nod5/det5mm_ft/src/env_nano5b.sh
export GPULOG_S=5
rm -rf $D/smoke; mkdir -p $NOD5_RESULTS
gpu_log_start
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
if ! preflight; then gpu_log_end "smoke：preflight 失敗，未訓練"; exit 1; fi
export nnUNet_n_proc_DA=10 nnUNet_compile=true D5_JOB_START=$T_JOB0 D5_NGPU=1 D5_MAX_EPOCHS=3 D5_MIN_EPOCHS=1 D5_DEADLINE=0 D5_SAVE_EVERY=1
date; $PY $D/src/s5_train_c5.py; RC=$?; date
tail -4 $D/logs/train_progress.csv
grep -E "D5:|Epoch time|Pseudo dice|train_loss|val_loss" $NOD5_RESULTS/$NOD5_DS/*/fold_0/training_log*.txt | tail -20
gpu_log_end "smoke：3 epoch（1×H100）rc=$RC"
mv $D/logs/train_progress.csv $D/logs/train_progress_smoke_${SLURM_JOB_ID}.csv 2>/dev/null
echo ALLDONE rc=$RC
