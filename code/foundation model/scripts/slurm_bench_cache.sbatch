#!/bin/bash
#SBATCH -p p01
#SBATCH -c 16
#SBATCH --mem=64G
#SBATCH -t 01:00:00
#SBATCH -J fm_bench_cache
#SBATCH -o /mnt/shared/p01/Tony/foundation_model/_bench/slurm_%j.log
# 用法：sbatch scripts/slurm_bench_cache.sbatch
module load slurm/slurm/26.05 2>/dev/null || true
R=/mnt/shared/p01/Tony/foundation_model
export PYTHONPATH=$R:$R/_pylib:$R/_pylib_zarr
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
mkdir -p $R/_bench
/mnt/shared/p01/Tony/envs/ctft/bin/python $R/scripts/bench_cache.py --index /mnt/shared/p01/Tony/fm_index/ALL.parquet --out $R/_bench --workers 8
