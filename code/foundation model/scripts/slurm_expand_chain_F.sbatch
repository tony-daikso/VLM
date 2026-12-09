#!/bin/bash
#SBATCH -p p01
#SBATCH -c 16
#SBATCH --mem=96G
#SBATCH -t 12:00:00
#SBATCH -J fm_expand_F
#SBATCH -o /mnt/shared/p01/Tony/fm_cache/_logs/expand_F_%j.log
# 階段 F：RSNA-ICH 轉檔完成後 -> 備份 ALL -> manifest 重掃（只掃新資料集 rsna_ich）-> 建快取 -> 合併 _done -> 重新統計
R=/mnt/shared/p01/Tony/foundation_model
export PYTHONPATH=$R:$R/_pylib OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
P=/mnt/shared/p01/Tony/envs/ctft/bin/python
I=/mnt/shared/p01/Tony/fm_index; CR=/mnt/shared/p01/Tony/fm_cache
cd $R
cp -p $I/ALL.parquet $I/ALL.parquet.bak_pre_rsna_$(date +%Y%m%d_%H%M)
$P -u scripts/build_manifest.py --datasets all --out $I --workers 16 --hu-sample 100 --resume
$P -u scripts/build_cache.py --datasets rsna_ich --cache-root $CR --index $I/ALL.parquet --workers 16 --resume
$P -u scripts/build_cache.py --datasets rsna_ich --cache-root $CR --index $I/ALL.parquet --workers 16 --resume --dry-run
$P -u scripts/build_cache.py --cache-root $CR --index $I/ALL.parquet --merge-done
$P -u scripts/pool_stats_expand.py --index $I/ALL.parquet --cache-root $CR --out $R/_runs/pool_expand_1209_with_rsna
echo F done
