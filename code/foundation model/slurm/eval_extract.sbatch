#!/bin/bash
#SBATCH --job-name=fm_eval_feat
#SBATCH --partition=p01
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=24
#SBATCH --mem=128G
#SBATCH --time=02:00:00
#SBATCH --output=/mnt/shared/p01/Tony/foundation_model/_runs/eval_inspect_pe/slurm_%x_%j.log
# INSPECT 凍結特徵抽取（1 GPU）。環境變數：
#   OUT_DIR（預設 _runs/eval_inspect_pe）、ENCODERS（空白分隔的 name=spec，spec 為 .pt 路徑或 random:SEED）、LIMIT（>0 為 benchmark）、WORKERS（預設 20）
# 範例（benchmark）：LIMIT=200 OUT_DIR=.../eval_bench ENCODERS="pilot=.../encoder_final.pt rand0=random:0" sbatch slurm/eval_extract.sbatch
BASE=/mnt/shared/p01/Tony/foundation_model
cd $BASE
export PYTHONPATH=$BASE:$BASE/_pylib OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 FM_BLOSC_THREADS=1
PY=/mnt/shared/p01/Tony/envs/ctft/bin/python
OUT_DIR=${OUT_DIR:-$BASE/_runs/eval_inspect_pe}
mkdir -p $OUT_DIR
ARGS=""; for e in $ENCODERS; do ARGS="$ARGS --encoder $e"; done
hostname; date; nvidia-smi --query-gpu=name --format=csv,noheader
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader -l 5 > $OUT_DIR/util_${SLURM_JOB_ID}.csv &
UT=$!
T0=$(date +%s)
$PY scripts/eval_extract_features.py --out-dir $OUT_DIR $ARGS --limit ${LIMIT:-0} --workers ${WORKERS:-20}
RC=$?
EL=$(( $(date +%s) - T0 ))
kill $UT 2>/dev/null
echo "elapsed_s=$EL rc=$RC"
$PY scripts/eval_util_summary.py $OUT_DIR/util_${SLURM_JOB_ID}.csv --elapsed-s $EL --ngpu 1 | tee $OUT_DIR/util_summary_${SLURM_JOB_ID}.json
exit $RC
