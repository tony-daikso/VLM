#!/bin/bash
#SBATCH --job-name=fm_mae_mn
#SBATCH --partition=p01
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:h100:8
#SBATCH --cpus-per-task=192
#SBATCH --mem=800G
#SBATCH --time=12:00:00
#SBATCH --output=/mnt/shared/p01/Tony/foundation_model/_runs/slurm_%x_%j.log
#SBATCH --error=/mnt/shared/p01/Tony/foundation_model/_runs/slurm_%x_%j.log
# 多節點範本（尚未實跑驗證）。每節點 8 GPU、每節點 1 個 srun task 啟動 torchrun，c10d rendezvous。
# 擴大前提：單節點 8 GPU 的 gpu_util_1min 穩定 >= 70%（見 train_mae.sbatch 的使用原則）；成本 = 節點數 x 8 x 小時。
# 全域 batch = batch_size_per_gpu x 8 x 節點數；lr 依 base_lr x 全域 batch / 256 自動縮放。
# 提交：sbatch --nodes=2 slurm/train_mae_multinode.sbatch   （--time 一定要設）
source /usr/share/lmod/lmod/init/bash 2>/dev/null
module load slurm/slurm/26.05 2>/dev/null
set -eo pipefail
BASE=/mnt/shared/p01/Tony/foundation_model
PY=/mnt/shared/p01/Tony/envs/ctft/bin
cd "$BASE"
CONFIG=${CONFIG:-configs/train/mae_vit_b.yaml}
RUN_NAME=${RUN_NAME:-mae_mn_$(date +%m%d_%H%M)}
NUM_WORKERS=${NUM_WORKERS:-16}
MARGIN_MIN=${MARGIN_MIN:-8}
NGPU_PER_NODE=${NGPU_PER_NODE:-8}
HEAD=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -1)
PORT=${PORT:-29500}
LIM=$(squeue -h -j "$SLURM_JOB_ID" -o %l | head -1)
TL=$(echo "$LIM" | awk -v m="$MARGIN_MIN" '{d=0;t=$0; if(index(t,"-")){split(t,a,"-");d=a[1];t=a[2]}
     n=split(t,b,":"); s=0; for(i=1;i<=n;i++) s=s*60+b[i]; if(n==2) s=b[1]*60+b[2]; printf "%d", (d*86400+s)/60-m}')
echo "nodes=$SLURM_NNODES head=$HEAD gpus/node=$NGPU_PER_NODE run=$RUN_NAME time_limit_min=$TL"

# NCCL：先用 NCCL_DEBUG=INFO 跑一次小測確認走的是 IB/RoCE（log 出現 "NET/IB"）還是退回 socket，再決定是否設定下列變數。
# 登入節點 ibstat 只看到 rocep23s0（RoCE），計算節點的 NIC 數量與名稱需實測，不要憑空設：
#   export NCCL_IB_HCA=<實測名稱>      # 例如 "mlx5" 前綴或明確的 rocep* 清單
#   export NCCL_SOCKET_IFNAME=<管理網卡>
export NCCL_DEBUG=${NCCL_DEBUG:-WARN}
export TORCHINDUCTOR_COMPILE_THREADS=8
export OMP_NUM_THREADS=2
export PYTHONPATH=$BASE:$BASE/_pylib
export NGPU_PER_NODE HEAD PORT CONFIG RUN_NAME NUM_WORKERS TL PY EXTRA_ARGS

srun --kill-on-bad-exit=1 bash -c '
$PY/torchrun --nnodes=$SLURM_NNODES --nproc_per_node=$NGPU_PER_NODE \
    --rdzv_backend=c10d --rdzv_endpoint=$HEAD:$PORT --rdzv_id=$SLURM_JOB_ID \
    scripts/train_mae.py --config $CONFIG --run-name $RUN_NAME --resume auto --time-limit-min $TL \
    --set data.num_workers=$NUM_WORKERS $EXTRA_ARGS'
