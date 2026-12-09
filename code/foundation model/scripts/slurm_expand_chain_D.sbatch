#!/bin/bash
#SBATCH -p p01
#SBATCH -c 16
#SBATCH --mem=64G
#SBATCH -t 08:00:00
#SBATCH -J fm_expand_D
#SBATCH -o /mnt/shared/p01/Tony/fm_cache/_logs/expand_D_%j.log
# 階段 D：合併 _done、收尾補缺（單 shard）、再合併、統計
R=/mnt/shared/p01/Tony/foundation_model
export PYTHONPATH=$R:$R/_pylib OMP_NUM_THREADS=1
P=/mnt/shared/p01/Tony/envs/ctft/bin/python
I=/mnt/shared/p01/Tony/fm_index; CR=/mnt/shared/p01/Tony/fm_cache
cd $R
DS=$(cat $CR/_logs/chain_datasets.txt)
$P -u scripts/build_cache.py --cache-root $CR --index $I/ALL.parquet --merge-done
$P -u scripts/build_cache.py --datasets "$DS" --cache-root $CR --index $I/ALL.parquet --workers 16 --resume --shard 0/1
$P -u scripts/build_cache.py --datasets "$DS" --cache-root $CR --index $I/ALL.parquet --workers 16 --resume --dry-run
$P -u scripts/build_cache.py --cache-root $CR --index $I/ALL.parquet --merge-done
$P -u scripts/pool_stats_expand.py --index $I/ALL.parquet --cache-root $CR --out $R/_runs/pool_expand_1209
echo D done
