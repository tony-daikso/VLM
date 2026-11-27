#!/bin/bash
#SBATCH -J n5ft_pp
#SBATCH -A MST113181
#SBATCH -p normal
#SBATCH --gres=gpu:1
#SBATCH -c 12
#SBATCH -t 01:30:00
#SBATCH -o /work/u3254574/Tony/nod5/det5mm_ft/logs/slurm_%j.out
# nnU-Net preprocessing of Dataset952 on nano5b (transfer-light plan): A group's C5 copy on nano5b + labels_c5 (made on CT-rate)
# -> nnUNetPlans_3d_fullres. The heavy part (order-3 / order-1 resampling, float64) runs on the H100; 10 CPU workers do
# crop / CTNormalization / foreground locations / blosc2 save. No answer generation, no cleaning, no simulation here.
# Resumable (cases with .pkl are skipped). Then splits_final.json (fold 0 = val). nvidia-smi every 10 s.
source /work/u3254574/Tony/nod5/det5mm_ft/src/env_nano5b.sh
export GPULOG_S=10 NOD5_O=$W/nod5 NOD5_FT=$D NOD5_LISTS=$D/lists NOD5_PP_DEVICE=cuda
export NOD5_C5=${NOD5_C5_NANO:-$W/nod5/ft_cache5}
gpu_log_start
nvidia-smi --query-gpu=name,memory.total --format=csv
date; $PY $D/src/s2_build_c5.py --ids-file $D/lists/batch1_5k_ids.txt --workers 10 --pp-only --tag pp_nano; RC=$?; date
du -sh $nnUNet_preprocessed/$NOD5_DS/nnUNetPlans_3d_fullres
$PY $D/src/s4_setup_c5.py --splits; RC2=$?
gpu_log_end "Dataset952 前處理（H100 重取樣＋10 CPU）rc=$RC/$RC2"
echo ALLDONE rc=$RC splits_rc=$RC2
