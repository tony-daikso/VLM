#!/bin/bash
#SBATCH --job-name=fm_viz100k
#SBATCH --partition=p01
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=00:20:00
#SBATCH --output=/mnt/shared/p01/Tony/foundation_model/_runs/slurm_%x_%j.log
BASE=/mnt/shared/p01/Tony/foundation_model
cd $BASE
export PYTHONPATH=$BASE:$BASE/_pylib OMP_NUM_THREADS=4
PY=/mnt/shared/p01/Tony/envs/ctft/bin/python
# 最新「已寫完」ckpt：mtime 超過 5 分鐘者中最新的 step ckpt
LATEST=${LATEST_CKPT:-$(find $BASE/_runs/vitb_100k -name "ckpt_step*.pt" -mmin +5 -printf "%T@ %p\n" | sort -n | tail -1 | cut -d" " -f2)}
echo latest=$LATEST
$PY scripts/viz_vitb_100k.py --out ${VIZ_OUT:-$BASE/_runs/viz_vitb_100k} --latest $LATEST
