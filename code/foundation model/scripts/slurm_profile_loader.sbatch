#!/bin/bash
#SBATCH --job-name=fm_prof
#SBATCH --partition=p01
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:20:00
#SBATCH --output=/mnt/shared/p01/Tony/foundation_model/_runs/slurm_%x_%j.log
BASE=/mnt/shared/p01/Tony/foundation_model
cd $BASE
export PYTHONPATH=$BASE:$BASE/_pylib OMP_NUM_THREADS=1
mkdir -p $BASE/_runs/profile
/mnt/shared/p01/Tony/envs/ctft/bin/python scripts/profile_loader.py --samples 300 --out $BASE/_runs/profile/profile_orig.json
