#!/bin/bash
#SBATCH --job-name=fm_cache
#SBATCH --partition=p01
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --array=0-0
#SBATCH --output=/mnt/shared/p01/Tony/fm_cache/_logs/fm_cache_%A_%a.log
# CPU 作業（無 GPU）。--array=0-(N-1) 對應 --shard i/N；全部完成後執行一次：
#   build_cache.py --cache-root ... --index ... --merge-done
# 用法：DATASETS=merlin,inspect sbatch --array=0-3 scripts/slurm_build_cache.sbatch   （shard 數 = array 長度，由 NSHARD 指定）
# 注意：#SBATCH --output 目錄必須事先存在：mkdir -p /mnt/shared/p01/Tony/fm_cache/_logs
DATASETS=${DATASETS:-all}
NSHARD=${NSHARD:-${SLURM_ARRAY_TASK_COUNT:-1}}
CACHE_ROOT=${CACHE_ROOT:-/mnt/shared/p01/Tony/fm_cache}
INDEX=${INDEX:-/mnt/shared/p01/Tony/fm_index/ALL.parquet}
EXTRA=${EXTRA:---resume}
R=/mnt/shared/p01/Tony/foundation_model
cd $R || exit 1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PYTHONPATH=$R:$R/_pylib exec /mnt/shared/p01/Tony/envs/ctft/bin/python -u scripts/build_cache.py \
  --datasets "$DATASETS" --cache-root "$CACHE_ROOT" --index "$INDEX" --workers ${SLURM_CPUS_PER_TASK:-16} \
  --shard ${SLURM_ARRAY_TASK_ID:-0}/$NSHARD $EXTRA
