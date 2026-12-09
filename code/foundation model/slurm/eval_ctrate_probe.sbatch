#!/bin/bash
#SBATCH --job-name=fm_ctrate_probe
#SBATCH --partition=p01
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --time=03:00:00
#SBATCH --output=/mnt/shared/p01/Tony/foundation_model/_runs/eval_ctrate/slurm_%x_%j.log
# CT-RATE 多標籤線性探針（CPU）。環境變數：PRETRAINED（特徵檔名，必填）、FEAT_DIR（預設 _runs/eval_ctrate）、RANDOM_NAMES（預設 "rand0 rand1 rand2"）
BASE=/mnt/shared/p01/Tony/foundation_model
cd $BASE
export PYTHONPATH=$BASE:$BASE/_pylib OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
/mnt/shared/p01/Tony/envs/ctft/bin/python scripts/eval_ctrate_probe.py --feat-dir ${FEAT_DIR:-$BASE/_runs/eval_ctrate} \
    --pretrained $PRETRAINED --random ${RANDOM_NAMES:-rand0 rand1 rand2} --n-jobs ${NJOBS:-30}
