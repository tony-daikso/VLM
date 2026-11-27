#!/bin/bash
#SBATCH -J d5_train
#SBATCH -A MST113181
#SBATCH -p normal
#SBATCH --gres=gpu:1
#SBATCH -c 12
#SBATCH -t 03:10:00
#SBATCH -o /work/james128333/Tony/det5mm/logs/slurm_%j.out
# step 5 only (GPU-bound): fine-tune Dataset913 on the already-built Dataset951 (4,999 x {s5, rT}). No build in this job.
# fail fast: s4_setup aborts within seconds if < 4,990 preprocessed pairs; training budget 2 h 45 min (deadline -> epochs).
source /work/james128333/Tony/det5mm/src/env.sh
gpu_log_start
nvidia-smi --query-gpu=name,memory.total --format=csv
if ! $PY $D/src/s4_setup.py; then gpu_log_end "訓練（資料檢查失敗，未訓練）"; exit 1; fi
export nnUNet_n_proc_DA=${D5_DA:-10} nnUNet_compile=true D5_JOB_START=$T_JOB0 D5_NGPU=1 D5_MAX_EPOCHS=200 D5_MIN_EPOCHS=30
export D5_DEADLINE=$(( $(date +%s) + 2 * 3600 + 2700 )) D5_SPENT_BEFORE_NTD=237 D5_GPU_RATE_NTD=${D5_RATE:-25}
date; $PY $D/src/s5_train.py; RC=$?; date
gpu_log_end "微調訓練（1×GPU）rc=$RC"
echo ALLDONE
