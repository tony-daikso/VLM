#!/bin/bash
#SBATCH --job-name=fm_b16
#SBATCH --partition=p01
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:h100:8
#SBATCH --exclusive
#SBATCH --cpus-per-task=224
#SBATCH --mem=900G
#SBATCH --exclude=cnode2-002
#SBATCH --time=00:15:00
#SBATCH --output=/mnt/shared/p01/Tony/foundation_model/_runs/slurm_%x_%j.log
#SBATCH --error=/mnt/shared/p01/Tony/foundation_model/_runs/slurm_%x_%j.log
# 16 卡（2 節點 x 8 H100）擴展 benchmark：A) 16 卡 每卡 64（全域 1024）；B) 16 卡 每卡 32（全域 512）；C) 單節點 8 卡 每卡 64（同批節點的對照）。
# 輸出：_runs/bench16/{A,B,C}/（log.jsonl、log_rank*.jsonl、nvsmi_*.csv、NCCL log）。不存週期 ckpt；結束後 ckpt 由本腳本刪除。
# 取樣設定同正式預訓練：K=1 align=0 NUM_WORKERS=24、單線程環境變數。
source /usr/share/lmod/lmod/init/bash 2>/dev/null
module load slurm/slurm/26.05 2>/dev/null
BASE=/mnt/shared/p01/Tony/foundation_model
PY=/mnt/shared/p01/Tony/envs/ctft/bin
ROOT=$BASE/_runs/bench16
mkdir -p "$ROOT"; cd "$BASE"
HEAD=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -1)
echo "nodes=$SLURM_JOB_NODELIST head=$HEAD"
export NCCL_SOCKET_IFNAME=ibp NCCL_IB_HCA=mlx5_0,mlx5_3,mlx5_4,mlx5_5,mlx5_6,mlx5_8,mlx5_9,mlx5_10  # 只用 IB HCA；排除 RoCE 的 mlx5_7（預設全選時 2581 在第 77 次 all-reduce hang）
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 FM_BLOSC_THREADS=1
export TORCHINDUCTOR_COMPILE_THREADS=8 PYTHONPATH=$BASE:$BASE/_pylib PY BASE ROOT HEAD
{ echo "== env $(date)"; scontrol show hostnames "$SLURM_JOB_NODELIST"; ls /sys/class/infiniband; ibstat 2>/dev/null | grep -E "^CA |State|Rate|Link layer"
  ip -br addr | head -20; nvidia-smi topo -m | head -30; } > "$ROOT/env_info.txt" 2>&1

run_cond() {  # name nnodes bs steps nccl_debug
  local C=$1 NN=$2 BS=$3 STEPS=$4 DBG=$5 XA=${6:-} PORT=$((29600 + RANDOM % 300))
  mkdir -p "$ROOT/$C"
  echo "=== cond $C nodes=$NN bs/gpu=$BS steps=$STEPS $(date)"
  export C NN BS STEPS DBG PORT XA
  timeout -s TERM ${TMO:-330} srun --nodes=$NN --ntasks=$NN --ntasks-per-node=1 --kill-on-bad-exit=1 bash -c '
    H=$(hostname)
    nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv -l 2 > $ROOT/$C/nvsmi_$H.csv &
    P1=$!
    if [ "$DBG" = INFO ]; then export NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,NET,GRAPH NCCL_DEBUG_FILE=$ROOT/$C/nccl_%h_%p.log; else export NCCL_DEBUG=WARN; fi
    $PY/torchrun --nnodes=$NN --nproc_per_node=8 --rdzv_backend=c10d --rdzv_endpoint=$HEAD:$PORT --rdzv_id=${SLURM_JOB_ID}_$C \
      ${TRAIN_PY:-scripts/train_mae.py} --config configs/train/mae_vit_b.yaml --run-name $C --out-root $ROOT --resume none --max-steps $STEPS \
      --set data.num_workers=24 data.K=1 data.align=0 train.batch_size_per_gpu=$BS train.total_steps=$STEPS optim.warmup_steps=40 train.save_every=1000000 train.val_every=1000000 train.log_every=10 $XA
    RC=$?
    kill $P1 2>/dev/null; exit $RC'
  echo "cond $C rc=$? $(date)"
  rm -f "$ROOT/$C"/ckpt*.pt "$ROOT/$C"/encoder_final.pt   # 只刪自己 bench16 的輸出
}
if [ "${MODE:-real}" = pair ]; then
  TMO=120 run_cond S16 2 64 100 WARN --synthetic
elif [ "${MODE:-real}" = var2 ]; then
  TMO=100 NCCL_NVLS_ENABLE=0 run_cond V_nvls0 2 64 100 WARN --synthetic
  TMO=100 NCCL_ALGO=Ring run_cond V_ring 2 64 100 WARN --synthetic
  TMO=100 NCCL_CUMEM_ENABLE=0 run_cond V_cumem0 2 64 100 WARN --synthetic
elif [ "${MODE:-real}" = stack ]; then
  STACK_DIR=$ROOT/stacks STACK_AFTER=60 TRAIN_PY=scripts/_stackdump_wrap.py TMO=100 run_cond S16 2 64 100 WARN --synthetic
elif [ "${MODE:-real}" = var ]; then   # 合成資料 16 卡，逐一測 NCCL 變體（各 100 s 逾時）
  TMO=100 NCCL_IB_DISABLE=1 run_cond V_tcp 2 64 100 WARN --synthetic
  TMO=100 NCCL_NET_GDR_LEVEL=0 run_cond V_nogdr 2 64 100 WARN --synthetic
  TMO=100 NCCL_IB_HCA=mlx5_0 run_cond V_hca1 2 64 100 WARN --synthetic
  TMO=100 NCCL_IB_QPS_PER_CONNECTION=1 NCCL_CROSS_NIC=0 run_cond V_qp1 2 64 100 WARN --synthetic
elif [ "${MODE:-real}" = synth ]; then
  TMO=150 run_cond S16 2 64 200 WARN --synthetic
  TMO=150 run_cond S8 1 64 200 WARN --synthetic
  TMO=300 run_cond A 2 64 400 INFO
else
run_cond A 2 64 400 INFO
run_cond B 2 32 500 WARN
fi
echo done
