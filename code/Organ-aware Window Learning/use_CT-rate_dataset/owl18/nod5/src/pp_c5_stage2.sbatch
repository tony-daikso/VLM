#!/bin/bash
#SBATCH -J n5ft_pp2
#SBATCH -A MST113181
#SBATCH -p normal
#SBATCH --gres=gpu:1
#SBATCH -c 12
#SBATCH -t 00:50:00
#SBATCH -o /work/u3254574/Tony/nod5/det5mm_ft/logs/slurm_%j.out
# Dataset952 preprocessing, STAGE 2: the full batch1_5k list with the same program (cases with .pkl from stage 1 are
# skipped, i.e. only the ~2,226 late arrivals are processed), then splits_final.json (fold 0 = val; aborts if < 4,990 cases).
# Submit only after A group confirms the CT-rate half of ft_cache5 is complete on nano5b. nvidia-smi every 10 s.
source /work/u3254574/Tony/nod5/det5mm_ft/src/env_nano5b.sh
export GPULOG_S=10 NOD5_O=$W/nod5 NOD5_FT=$D NOD5_LISTS=$D/lists NOD5_PP_DEVICE=cuda
export NOD5_C5=${NOD5_C5_NANO:-$W/nod5/ft_cache5}
miss=0; while read i; do [ -f $NOD5_C5/meta/$i.json ] && [ -f $NOD5_C5/C/$i.b2 ] || miss=$((miss+1)); done < $D/lists/batch1_5k_ids.txt
echo "C5 still missing on nano5b: $miss"
gpu_log_start
nvidia-smi --query-gpu=name,memory.total --format=csv
date; $PY $D/src/s2_build_c5.py --ids-file $D/lists/batch1_5k_ids.txt --workers 10 --pp-only --tag pp_stage2; RC=$?; date
du -sh $nnUNet_preprocessed/$NOD5_DS/nnUNetPlans_3d_fullres
$PY $D/src/s4_setup_c5.py --splits; RC2=$?
gpu_log_end "Dataset952 前處理第二段＋splits rc=$RC/$RC2"
echo ALLDONE rc=$RC splits_rc=$RC2
[ $RC = 0 ] && [ $RC2 = 0 ]
