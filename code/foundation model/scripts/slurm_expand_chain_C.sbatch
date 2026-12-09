#!/bin/bash
#SBATCH -p p01
#SBATCH -c 16
#SBATCH --mem=64G
#SBATCH -t 12:00:00
#SBATCH -J fm_expand_C
#SBATCH -o /mnt/shared/p01/Tony/fm_cache/_logs/expand_C_%A_%a.log
# 階段 C：依 chain_datasets.txt 全部資料集補快取（--resume；新資料集 panorama／luna25／flare_task4 新增）
R=/mnt/shared/p01/Tony/foundation_model
export PYTHONPATH=$R:$R/_pylib OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
DS=$(cat /mnt/shared/p01/Tony/fm_cache/_logs/chain_datasets.txt)
cd $R
exec /mnt/shared/p01/Tony/envs/ctft/bin/python -u scripts/build_cache.py --datasets "$DS" \
  --cache-root /mnt/shared/p01/Tony/fm_cache --index /mnt/shared/p01/Tony/fm_index/ALL.parquet \
  --workers 16 --shard ${SLURM_ARRAY_TASK_ID}/${SLURM_ARRAY_TASK_COUNT} --resume
