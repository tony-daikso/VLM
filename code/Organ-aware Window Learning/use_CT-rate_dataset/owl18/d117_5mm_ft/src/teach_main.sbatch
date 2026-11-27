#!/bin/bash
#SBATCH -J d117_teach
#SBATCH -A MST113181
#SBATCH -p normal
#SBATCH --gres=gpu:1
#SBATCH -c 12
#SBATCH -t 02:30:00
#SBATCH -o /work/u3254574/Tony/d117_5mm_ft/logs/slurm_%j.out
# thin-slice Dataset117 teacher (GPU, main process) on QC + monitor + train volumes, CPU pool builds Dataset952 (s5, rT).
source /work/u3254574/Tony/d117_5mm_ft/src/env.sh
cd $D
gpu_log_start
nvidia-smi --query-gpu=name,memory.total --format=csv
$PY -c "import torch;x=torch.randn(1,1,32,32,32,device='cuda');w=torch.randn(4,1,3,3,3,device='cuda');print('cudnn ok',torch.backends.cudnn.version(),torch.nn.functional.conv3d(x,w).shape)" || { gpu_log_end "環境檢查失敗"; exit 1; }
date; $PY src/d117_teacher.py --list lists/ids_qc.txt:qc --list lists/ids_monitor.txt:monitor --list lists/ids_train.txt:train \
   --workers ${D1_W:-10} --io-workers 6 --tag main ${D1_STREAM:+--stream} ${D1_UNTIL:+--stream-until $D1_UNTIL}; RC=$?; date
gpu_log_end "薄切教師＋Dataset952 建置（1×GPU）rc=$RC"
echo ALLDONE
