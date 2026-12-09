#!/bin/bash
#SBATCH --job-name=fm_m3_flip
#SBATCH --partition=p01
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=00:40:00
#SBATCH --output=/mnt/shared/p01/Tony/foundation_model/_runs/m3_flip/slurm_%x_%j.log
# AMOS 探針翻轉增強影響評估：RUN="mode:seed"（flip=0），其餘同 eval_seg_train（2000 iter、bs 4）；輸出 _runs/m3_flip
BASE=/mnt/shared/p01/Tony/foundation_model
cd $BASE
export PYTHONPATH=$BASE:$BASE/_pylib OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 FM_BLOSC_THREADS=1
PY=/mnt/shared/p01/Tony/envs/ctft/bin/python
mkdir -p $BASE/_runs/m3_flip
r=${RUN:-frozen:0}
$PY scripts/m3_flip_ablation.py --flip 0 --encoder vitb_100k=$BASE/_runs/vitb_100k/encoder_final.pt --mode ${r%%:*} --seed ${r##*:} \
   --iters 2000 --bs 4 --table $BASE/_runs/eval_amos_seg/masks/amos_table.csv --out-dir $BASE/_runs/m3_flip --workers 12
