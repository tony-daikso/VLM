#!/bin/bash
#SBATCH --job-name=fm_bench1
#SBATCH --partition=p01
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=00:40:00
#SBATCH --output=/mnt/shared/p01/Tony/foundation_model/_bench/slurm_%j.log
#SBATCH --error=/mnt/shared/p01/Tony/foundation_model/_bench/slurm_%j.log
# 1 GPU benchmark（合成資料）。登入節點先：source /usr/share/lmod/lmod/init/bash; module load slurm/slurm/26.05; sbatch slurm/bench_1gpu.sbatch
source /usr/share/lmod/lmod/init/bash 2>/dev/null
module load slurm/slurm/26.05 2>/dev/null
set -e
BASE=/mnt/shared/p01/Tony/foundation_model
cd $BASE
PY=/mnt/shared/p01/Tony/envs/ctft/bin/python
# job 2204：torch.compile 10 分鐘仍未編完（推測 inductor 依 224 核開 worker，cgroup 只有 16 核；未驗證）
export TORCHINDUCTOR_COMPILE_THREADS=8
export TORCHINDUCTOR_CACHE_DIR=/tmp/inductor_${USER}_${SLURM_JOB_ID}
hostname; nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
$PY -c "import torch;print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
$PY scripts/bench_gpu.py --out-dir $BASE/_bench --docs-md $BASE/_bench/gpu_benchmark_docs.md --budget-min 33
