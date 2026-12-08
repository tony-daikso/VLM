#!/bin/bash
#SBATCH --job-name=fm_manifest
#SBATCH --partition=p01
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=/mnt/shared/p01/Tony/fm_index/_logs/fm_manifest_%j.log
# 全量 manifest 掃描（CPU only）。tar.gz 每個 tar 一個行程做一次循序串流；--resume 可中斷續跑。
cd /mnt/shared/p01/Tony/foundation_model || exit 1
PYTHONPATH=/mnt/shared/p01/Tony/foundation_model exec /mnt/shared/p01/Tony/envs/ctft/bin/python -u scripts/build_manifest.py \
  --datasets all --out /mnt/shared/p01/Tony/fm_index --workers 16 --hu-sample 100 --resume
