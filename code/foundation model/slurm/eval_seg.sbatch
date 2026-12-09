#!/bin/bash
#SBATCH --job-name=fm_eval_seg
#SBATCH --partition=p01
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --output=/mnt/shared/p01/Tony/foundation_model/_runs/eval_amos_seg/slurm_%x_%j.log
# AMOS22 分割探針（1 GPU，依序跑多個 mode:seed）。環境變數：
#   ENC（name=spec，必填）、RUNS（空白分隔 "mode:seed"，預設 "frozen:0"）、ITERS（預設 2000）、BS（預設 4）、
#   OUT_DIR（預設 _runs/eval_amos_seg）、EXTRA（附加參數，例如 "--bench"）
BASE=/mnt/shared/p01/Tony/foundation_model
cd $BASE
export PYTHONPATH=$BASE:$BASE/_pylib OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 FM_BLOSC_THREADS=1
PY=/mnt/shared/p01/Tony/envs/ctft/bin/python
OUT_DIR=${OUT_DIR:-$BASE/_runs/eval_amos_seg}
mkdir -p $OUT_DIR
hostname; date; nvidia-smi --query-gpu=name --format=csv,noheader
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader -l 5 > $OUT_DIR/util_${SLURM_JOB_ID}.csv &
UT=$!
T0=$(date +%s)
RC=0
for r in ${RUNS:-frozen:0}; do
  $PY scripts/eval_seg_train.py --encoder "$ENC" --mode ${r%%:*} --seed ${r##*:} --iters ${ITERS:-2000} --bs ${BS:-4} \
      --table $BASE/_runs/eval_amos_seg/masks/amos_table.csv --out-dir $OUT_DIR --workers 12 $EXTRA || RC=$?
done
EL=$(( $(date +%s) - T0 ))
kill $UT 2>/dev/null
echo "elapsed_s=$EL rc=$RC"
$PY scripts/eval_util_summary.py $OUT_DIR/util_${SLURM_JOB_ID}.csv --elapsed-s $EL --ngpu 1 | tee $OUT_DIR/util_summary_${SLURM_JOB_ID}.json
exit $RC
