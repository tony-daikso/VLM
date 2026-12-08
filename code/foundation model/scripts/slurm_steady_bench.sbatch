#!/bin/bash
#SBATCH --job-name=fm_steady
#SBATCH --partition=p01
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=00:40:00
#SBATCH --output=/mnt/shared/p01/Tony/foundation_model/_runs/slurm_%x_%j.log
# 1 GPU 穩態吞吐：(a) dataloader 純吞吐 N=16/24/32；(b) 以最佳 N 跑 1500 步真實資料訓練並整段記錄 nvidia-smi。
# 環境變數：NS（預設 "16 24 32"）、FAST=1 使用 ssl_dataset_fast、TAG（輸出目錄後綴）、EXTRA（附加 --set）
BASE=/mnt/shared/p01/Tony/foundation_model
cd $BASE
export PYTHONPATH=$BASE:$BASE/_pylib OMP_NUM_THREADS=2
PY=/mnt/shared/p01/Tony/envs/ctft/bin
TAG=${TAG:-steady_1gpu}
OUT=$BASE/_runs/$TAG
mkdir -p $OUT
NS=${NS:-"16 24 32"}
FASTARG=""; [ "${FAST:-0}" = "1" ] && FASTARG="--fast"
hostname; date; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo "cpus=$SLURM_CPUS_PER_TASK"; uptime
for N in $NS; do
  echo "=== loader bench N=$N"
  $PY/python scripts/bench_loader_steady.py --workers $N --batches 700 --warm 100 --max-seconds 150 $FASTARG --out $OUT/loader_N$N.json
  sleep 3
done
BEST=$($PY/python - <<PY
import json,glob
r=[json.load(open(p)) for p in glob.glob("$OUT/loader_N*.json")]
r.sort(key=lambda x:-x["steady_crops_per_s"])
top=r[0]
for x in sorted(r,key=lambda x:x["workers"]):
    if x["steady_crops_per_s"]>=0.97*top["steady_crops_per_s"]:
        top=x;break
print(top["workers"])
PY
)
echo "=== best N=$BEST"
[ "${LOADER_ONLY:-0}" = "1" ] && exit 0
nvidia-smi --query-gpu=timestamp,utilization.gpu,utilization.memory,memory.used,power.draw --format=csv,noheader,nounits -l 2 > $OUT/nvidia_smi.csv &
SMI=$!
$PY/torchrun --standalone --nproc_per_node=1 scripts/train_mae.py \
  --config configs/train/mae_vit_b.yaml --run-name $TAG --resume none --time-limit-min 17 --max-steps 1500 \
  --set data.num_workers=$BEST train.total_steps=1500 optim.warmup_steps=100 train.steps_per_epoch=1500 train.val_every=1500 train.save_every=1500 train.log_every=20 $EXTRA
kill $SMI 2>/dev/null
date
