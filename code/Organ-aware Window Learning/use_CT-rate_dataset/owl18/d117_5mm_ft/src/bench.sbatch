#!/bin/bash
#SBATCH -J d117_bench
#SBATCH -A MST113181
#SBATCH -p dev
#SBATCH --gres=gpu:1
#SBATCH -c 12
#SBATCH -t 00:45:00
#SBATCH -o /work/u3254574/Tony/d117_5mm_ft/logs/slurm_%j.out
# 1-GPU benchmark: (a) thin teacher on 20 QC + 60 monitor volumes with concurrent CPU build, (b) 3-epoch smoke fine-tune
# on the built monitor cases (separate results dir; the real run starts from the pretrained weights again).
source /work/u3254574/Tony/d117_5mm_ft/src/env.sh
cd $D
gpu_log_start
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
$PY -c "import torch;x=torch.randn(1,1,32,32,32,device='cuda');w=torch.randn(4,1,3,3,3,device='cuda');print('cudnn ok',torch.backends.cudnn.version(),torch.nn.functional.conv3d(x,w).shape)" || { gpu_log_end "環境檢查失敗"; exit 1; }
[ -n "$SKIP_TEACH" ] && RC1=0 || { date; $PY src/d117_teacher.py --list lists/bench_qc.txt:qc --list lists/bench_mon.txt:monitor --workers 10 --tag bench; RC1=$?; date; }
export nnUNet_n_proc_DA=${D1_DA:-10} nnUNet_compile=true D1_JOB_START=$T_JOB0 D1_SMOKE=1 D1_MIN_TRAIN=20 D1_MAX_EPOCHS=4 D1_MIN_EPOCHS=4
export nnUNet_results=$D/smoke_results
$PY src/d117_fixlocs.py
[ $RC1 = 0 ] || { gpu_log_end "teacher failed rc $RC1"; exit 1; }
date; timeout 1500 $PY src/d117_train.py; RC2=$?; date
gpu_log_end "benchmark: teacher 80 + smoke FT 4 epochs (rc $RC1/$RC2)"
echo ALLDONE
