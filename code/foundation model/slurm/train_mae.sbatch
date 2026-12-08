#!/bin/bash
#SBATCH --job-name=fm_mae
#SBATCH --partition=p01
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:h100:8
#SBATCH --cpus-per-task=224
#SBATCH --mem=900G
#SBATCH --time=12:00:00
#SBATCH --output=/mnt/shared/p01/Tony/foundation_model/_runs/slurm_%x_%j.log
#SBATCH --error=/mnt/shared/p01/Tony/foundation_model/_runs/slurm_%x_%j.log
# 單節點 MAE 預訓練（torchrun --standalone）。上面 #SBATCH 預設是 8 GPU；GPU 數不同時在提交時覆寫，
# CPU／記憶體隨 GPU 數縮放（節點 224 邏輯核＝112 實體核、約 1.8 TB、8 H100）。8 卡 = 整個節點（--cpus-per-task=224；調校作業另加 --exclusive）、--mem=900G（頁面快取已佔 600–1100 GB）：
#   1 GPU 小規模：  NGPU=1 sbatch --gres=gpu:h100:1 --cpus-per-task=24  --mem=100G --time=00:30:00 slurm/train_mae.sbatch
#   8 GPU：         sbatch slurm/train_mae.sbatch
# 可用環境變數（sbatch 預設會匯出）：
#   CONFIG（預設 configs/train/mae_vit_b.yaml）、RUN_NAME、NGPU（預設取 Slurm 分配數）、
#   EXTRA_ARGS（附加給 train_mae.py，例如 "--max-steps 300 --set train.total_steps=300 train.warmup_steps=30"）、
#   NUM_WORKERS（每 rank 的 dataloader worker，預設 24；8 卡調校結論見 docs/steady_state_benchmark.md「8 卡調校」）、
#   FM_K／FM_ALIGN（每體積連續 crop 數／chunk 對齊，預設 1／0＝不改變取樣分佈，8 卡約 1,753 samples/s；
#     選項 FM_K=4 FM_ALIGN=32：約 +44% 吞吐（2,525–2,602），但 crop 起點離散化為 32 體素格點、同批 64 crop 只來自 16 個體積；決策 2026-12-08 採保守的 1／0）、
#   FM_IO_THREADS（worker 內並行 pread 的執行緒數，預設 0=關；8 卡測試無效益）、MARGIN_MIN（到時限前幾分鐘存檔結束，預設 8）
#
# 使用原則（成本 = GPU 數 x 小時；不要為了「看起來快」空轉 GPU）：
#   1) 先 1 GPU 小規模（--max-steps 300），看日誌 gpu_util_1min、data_wait_frac、samples_per_s；
#   2) GPU 使用率 >= 70% 且資料等待比例低，才擴大到單節點 8 GPU；8 GPU 仍 >= 70% 才考慮多節點（train_mae_multinode.sbatch）；
#   3) 日誌出現「資料載入瓶頸」警告 -> 先處理資料（worker／I/O），不要加 GPU；
#   4) 每個作業都要有 --time 上限；腳本會在上限前 MARGIN_MIN 分鐘存檔並結束，續跑：同 RUN_NAME 再提交（--resume auto）。
# 登入節點提交：bash --login 之後 source /usr/share/lmod/lmod/init/bash; module load slurm/slurm/26.05
source /usr/share/lmod/lmod/init/bash 2>/dev/null
module load slurm/slurm/26.05 2>/dev/null
set -eo pipefail
BASE=/mnt/shared/p01/Tony/foundation_model
PY=/mnt/shared/p01/Tony/envs/ctft/bin
cd "$BASE"
export PYTHONPATH=$BASE:$BASE/_pylib
CONFIG=${CONFIG:-configs/train/mae_vit_b.yaml}
NGPU=${NGPU:-${SLURM_GPUS_ON_NODE:-8}}
NUM_WORKERS=${NUM_WORKERS:-24}
MARGIN_MIN=${MARGIN_MIN:-8}
RUN_NAME=${RUN_NAME:-mae_$(date +%m%d_%H%M)}

# 依 --time 計算 time-limit-min（含 d-hh:mm:ss 格式）
LIM=$(squeue -h -j "$SLURM_JOB_ID" -o %l 2>/dev/null | head -1)
TL=""
if [ -n "$LIM" ] && [ "$LIM" != "UNLIMITED" ]; then
  TL=$(echo "$LIM" | awk -v m="$MARGIN_MIN" '{d=0;t=$0; if(index(t,"-")){split(t,a,"-");d=a[1];t=a[2]}
       n=split(t,b,":"); s=0; for(i=1;i<=n;i++) s=s*60+b[i]; if(n==2) s=b[1]*60+b[2]; printf "%d", (d*86400+s)/60-m}')
fi

# ---- 環境 ----
export TORCHINDUCTOR_COMPILE_THREADS=8     # 本腳本不用 torch.compile；保留以防日後開啟（job 2204：cgroup 核數少於節點核數時 inductor 編譯極慢）
# 執行緒：128+ 個 worker 行程時，每個行程內再開多執行緒會 CPU 超訂；一律 1 條（worker_init_fn 也會再設一次）
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1} MKL_NUM_THREADS=${MKL_NUM_THREADS:-1} OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1}
export NUMEXPR_NUM_THREADS=${NUMEXPR_NUM_THREADS:-1} FM_BLOSC_THREADS=${FM_BLOSC_THREADS:-1}
export NCCL_DEBUG=${NCCL_DEBUG:-WARN}
# 單節點 8 GPU 走 NVLink，不需要設 NCCL_IB_*。多節點才需要；設定前先用 NCCL_DEBUG=INFO 小測確認 NIC 名稱（見 train_mae_multinode.sbatch）。
hostname; date
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
echo "--- IB/RoCE 裝置（供多節點參考）"; ls /sys/class/infiniband 2>&1 | head -20
(ibstat 2>/dev/null | grep -E "^CA |State|Rate|Link layer" | head -40) || true
echo "cpus=$SLURM_CPUS_PER_TASK mem=$SLURM_MEM_PER_NODE ngpu=$NGPU workers/rank=$NUM_WORKERS time_limit_min=$TL run=$RUN_NAME"
$PY/python -c "import torch;print(torch.__version__, torch.version.cuda, torch.cuda.device_count())"

TL_ARG=""; [ -n "$TL" ] && TL_ARG="--time-limit-min $TL"
$PY/torchrun --standalone --nproc_per_node="$NGPU" scripts/train_mae.py \
    --config "$CONFIG" --run-name "$RUN_NAME" --resume auto $TL_ARG \
    --set data.num_workers="$NUM_WORKERS" data.K="${FM_K:-1}" data.align="${FM_ALIGN:-0}" $EXTRA_ARGS
