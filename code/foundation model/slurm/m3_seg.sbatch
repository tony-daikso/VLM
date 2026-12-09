#!/bin/bash
#SBATCH --job-name=fm_m3_seg
#SBATCH --partition=p01
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=00:30:00
#SBATCH --output=/mnt/shared/p01/Tony/foundation_model/_runs/m3_seg/slurm_%x_%j.log
# M3 分割 sanity：1 GPU、<=30 分鐘；每個作業一個編碼器（ENC_NAME/ENC_SPEC，預設 vitb_100k；random 用 ENC_NAME=random0 ENC_SPEC=random:0）。只讀 vitb_100k，不寫入其目錄。
#   TABLES：含 seg_train.csv／seg_val.csv 的目錄（預設 _runs/m3_seg/tables，由 scripts/m3_make_tables.py 產生）
BASE=/mnt/shared/p01/Tony/foundation_model
cd $BASE
export PYTHONPATH=$BASE:$BASE/_pylib OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 FM_BLOSC_THREADS=1
PY=/mnt/shared/p01/Tony/envs/ctft/bin/python
OUT=$BASE/_runs/m3_seg
TABLES=${TABLES:-$OUT/tables}
ENC=$BASE/_runs/vitb_100k/encoder_final.pt
mkdir -p $OUT
hostname; date
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader -l 5 > $OUT/util_${SLURM_JOB_ID}.csv &
UT=$!
RC=0
e="${ENC_NAME:-vitb_100k}=${ENC_SPEC:-$ENC}"
$PY scripts/m3_seg_train.py --encoder "$e" --train-table $TABLES/seg_train.csv --val-table $TABLES/seg_val.csv \
    --head ${HEAD:-hybrid} --mode ${MODE:-ft} --iters ${ITERS:-900} --bs ${BS:-4} --workers 12 --max-val-per-set ${MAXVAL:-10} --out-dir $OUT || RC=$?

kill $UT 2>/dev/null
echo rc=$RC
exit $RC
