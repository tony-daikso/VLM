#!/bin/bash
#SBATCH --job-name=fm_steadyf
#SBATCH --partition=p01
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=00:40:00
#SBATCH --output=/mnt/shared/p01/Tony/foundation_model/_runs/slurm_%x_%j.log
# 改進版資料管線比較（1 GPU 節點，32 CPU）：loader 純吞吐 3 個變體（N=32），再以選定變體跑 1500 步真實資料訓練。
# 環境變數：VARIANT_TRAIN（a|b|c；預設 c）、NW（worker 數，預設 32）
BASE=/mnt/shared/p01/Tony/foundation_model
cd $BASE
export PYTHONPATH=$BASE:$BASE/_pylib OMP_NUM_THREADS=2
PY=/mnt/shared/p01/Tony/envs/ctft/bin
OUT=$BASE/_runs/steady_fast
mkdir -p $OUT
NW=${NW:-32}
hostname; date; echo "cpus=$SLURM_CPUS_PER_TASK"; uptime
run_loader() { # name, env...
  local name=$1; shift
  echo "=== loader variant $name ($*)"
  env "$@" $PY/python scripts/bench_loader_steady.py --workers $NW --batches 700 --warm 100 --max-seconds 150 --fast --out $OUT/loader_${name}_N$NW.json 2>&1 | grep -v "^Trace\|^Exception ign\|thread._stop\|TypeError"
  sleep 3
}
run_loader a FM_FAST_DS=0 FM_FAST_LOADER=1                       # 只換 loader（in_order=False），原資料集
run_loader b FM_FAST_DS=1 FM_FAST_LOADER=1 FM_FAST_K=1 FM_FAST_ALIGN=0   # 快速資料集 + in_order=False
run_loader c FM_FAST_DS=1 FM_FAST_LOADER=1 FM_FAST_K=4 FM_FAST_ALIGN=32  # + 每體積 4 crop + chunk 對齊
V=${VARIANT_TRAIN:-c}
case $V in
  a) export FM_FAST_DS=0 FM_FAST_LOADER=1;;
  b) export FM_FAST_DS=1 FM_FAST_LOADER=1 FM_FAST_K=1 FM_FAST_ALIGN=0;;
  c) export FM_FAST_DS=1 FM_FAST_LOADER=1 FM_FAST_K=4 FM_FAST_ALIGN=32;;
esac
echo "=== train variant $V"
nvidia-smi --query-gpu=timestamp,utilization.gpu,utilization.memory,memory.used,power.draw --format=csv,noheader,nounits -l 2 > $OUT/nvidia_smi.csv &
SMI=$!
$PY/torchrun --standalone --nproc_per_node=1 scripts/train_mae_fast.py \
  --config configs/train/mae_vit_b.yaml --run-name steady_fast_$V --resume none --time-limit-min 15 --max-steps 1500 \
  --set data.num_workers=$NW train.total_steps=1500 optim.warmup_steps=100 train.steps_per_epoch=1500 train.val_every=1500 train.save_every=1500 train.log_every=20
kill $SMI 2>/dev/null
date
