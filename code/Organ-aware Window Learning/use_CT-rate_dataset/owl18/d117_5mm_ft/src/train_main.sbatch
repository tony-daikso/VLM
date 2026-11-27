#!/bin/bash
#SBATCH -J d117_train
#SBATCH -A MST113181
#SBATCH -p normal
#SBATCH --gres=gpu:1
#SBATCH -c 12
#SBATCH -t 03:00:00
#SBATCH -o /work/u3254574/Tony/d117_5mm_ft/logs/slurm_%j.out
# fine-tune Dataset117 on Dataset952 (1 GPU). Budget D1_HOURS of training (deadline -> epochs); resumable from checkpoint_latest.
source /work/u3254574/Tony/d117_5mm_ft/src/env.sh
cd $D
gpu_log_start
nvidia-smi --query-gpu=name,memory.total --format=csv
$PY -c "import torch;x=torch.randn(1,1,32,32,32,device='cuda');w=torch.randn(4,1,3,3,3,device='cuda');print('cudnn ok',torch.backends.cudnn.version(),torch.nn.functional.conv3d(x,w).shape)" || { gpu_log_end "環境檢查失敗"; exit 1; }
export nnUNet_n_proc_DA=${D1_DA:-11} nnUNet_compile=true D1_JOB_START=$T_JOB0 D1_MAX_EPOCHS=${D1_MAX_EPOCHS:-300} D1_MIN_EPOCHS=20
export D1_DEADLINE=$(( $(date +%s) + $(awk -v h=${D1_HOURS:-3.5} 'BEGIN{printf "%d", h*3600}') ))
case "$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)" in *H200*) export D1_GPU_RATE_NTD=30;; *) export D1_GPU_RATE_NTD=25;; esac
date; $PY src/d117_train.py; RC=$?; date
gpu_log_end "Dataset117 5 mm 微調（1×GPU）rc=$RC"
echo ALLDONE
