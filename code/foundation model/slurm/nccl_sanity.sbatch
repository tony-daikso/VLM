#!/bin/bash
#SBATCH --job-name=fm_nccl
#SBATCH --partition=p01
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:h100:8
#SBATCH --exclusive
#SBATCH --exclude=cnode2-002,cnode2-003
#SBATCH --time=00:15:00
#SBATCH --output=/mnt/shared/p01/Tony/foundation_model/_runs/slurm_%x_%j.log
#SBATCH --error=/mnt/shared/p01/Tony/foundation_model/_runs/slurm_%x_%j.log
# 跨節點 NCCL 變體測試（各 150 s 逾時）。V1 只用 IB HCA（排除 RoCE 的 mlx5_7 與 down 的 mlx5_1/2）；V2 IB 全關走 TCP。
source /usr/share/lmod/lmod/init/bash 2>/dev/null; module load slurm/slurm/26.05 2>/dev/null
BASE=/mnt/shared/p01/Tony/foundation_model; PY=/mnt/shared/p01/Tony/envs/ctft/bin; cd $BASE; mkdir -p _runs/bench16
HEAD=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -1); export PY BASE HEAD
srun --ntasks=2 --ntasks-per-node=1 bash -c "hostname; ip -br addr"
v() { export V=$1 PORT=$((29700+RANDOM%200)); echo "=== $V $(date)"; shift
  srun --ntasks=2 --ntasks-per-node=1 env "$@" bash -c '$PY/torchrun --nnodes=2 --nproc_per_node=8 --rdzv_backend=c10d --rdzv_endpoint=$HEAD:$PORT --rdzv_id=${SLURM_JOB_ID}_$V scripts/nccl_sanity.py 300' > $BASE/_runs/bench16/sanity_$V.log 2>&1; echo rc=$?; grep -v -E "libibverbs|^$" $BASE/_runs/bench16/sanity_$V.log | tail -12 | cut -c1-250; }
v V1_ibonly NCCL_DEBUG=WARN NCCL_SOCKET_IFNAME=ibp NCCL_IB_HCA=mlx5_0,mlx5_3,mlx5_4,mlx5_5,mlx5_6,mlx5_8,mlx5_9,mlx5_10
v V2_tcp NCCL_DEBUG=WARN NCCL_SOCKET_IFNAME=ibp NCCL_IB_DISABLE=1
