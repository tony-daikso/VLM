#!/bin/bash
#SBATCH -p p01
#SBATCH -c 16
#SBATCH --mem=96G
#SBATCH -t 12:00:00
#SBATCH -J rsna_ich
#SBATCH -o /mnt/shared/p01/Tony/fm_cache/_logs/rsna_ich_%j.log
# LIMIT=40 先做小規模驗證（只轉 40 個 series）；LIMIT=0 全量。header 索引共用（slice_index.parquet）。
R=/mnt/shared/p01/Tony/foundation_model
export PYTHONPATH=$R:$R/_pylib OMP_NUM_THREADS=1
cd $R
exec /mnt/shared/p01/Tony/envs/ctft/bin/python -I -u scripts/rsna_ich_convert.py --zip /mnt/shared/p01/Tony/public_ct/RSNA-ICH/rsna-ihd-dataset.zip \
  --out /mnt/shared/p01/Tony/public_ct/RSNA-ICH/_series --workers 16 --limit-series ${LIMIT:-0}
