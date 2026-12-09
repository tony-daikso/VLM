#!/bin/bash
#SBATCH --job-name=fm_eval_probe
#SBATCH --partition=p01
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=/mnt/shared/p01/Tony/foundation_model/_runs/eval_inspect_pe/slurm_%x_%j.log
# 線性探針（CPU）。環境變數：PRETRAINED（特徵檔名，必填）、FEAT_DIR（預設 _runs/eval_inspect_pe）、RANDOM_NAMES（預設 "rand0 rand1 rand2"）
BASE=/mnt/shared/p01/Tony/foundation_model
cd $BASE
export PYTHONPATH=$BASE:$BASE/_pylib OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
/mnt/shared/p01/Tony/envs/ctft/bin/python scripts/eval_linear_probe.py --feat-dir ${FEAT_DIR:-$BASE/_runs/eval_inspect_pe} \
    --pretrained $PRETRAINED --random ${RANDOM_NAMES:-rand0 rand1 rand2} --layer-ablation
