#!/bin/bash
#SBATCH -J n5ft_pp1
#SBATCH -A MST113181
#SBATCH -p normal
#SBATCH --gres=gpu:1
#SBATCH -c 12
#SBATCH -t 01:00:00
#SBATCH -o /work/u3254574/Tony/nod5/det5mm_ft/logs/slurm_%j.out
# Dataset952 preprocessing, STAGE 1: only the batch1_5k cases whose C5 is already on nano5b (meta/<id>.json AND C/<id>.b2
# present; ids file built at job start). H100 does the resampling, 10 CPU workers crop / normalise / locations / save.
# No splits here (stage 2 does them after the rest arrives). Resumable: cases with .pkl are skipped. nvidia-smi every 10 s.
source /work/u3254574/Tony/nod5/det5mm_ft/src/env_nano5b.sh
export GPULOG_S=10 NOD5_O=$W/nod5 NOD5_FT=$D NOD5_LISTS=$D/lists NOD5_PP_DEVICE=cuda
export NOD5_C5=${NOD5_C5_NANO:-$W/nod5/ft_cache5}
IDS=$D/lists/pp_present_${SLURM_JOB_ID}.txt
while read i; do [ -f $NOD5_C5/meta/$i.json ] && [ -f $NOD5_C5/C/$i.b2 ] && [ -f $D/labels_c5/$i.npz ] && echo $i; done < $D/lists/batch1_5k_ids.txt > $IDS
echo "present-only ids: $(wc -l < $IDS) / $(wc -l < $D/lists/batch1_5k_ids.txt)"
gpu_log_start
nvidia-smi --query-gpu=name,memory.total --format=csv
date; $PY $D/src/s2_build_c5.py --ids-file $IDS --workers 10 --pp-only --tag pp_stage1; RC=$?; date
echo "preprocessed .pkl now: $(ls $nnUNet_preprocessed/$NOD5_DS/nnUNetPlans_3d_fullres | grep -c '_c5\.pkl$')"
du -sh $nnUNet_preprocessed/$NOD5_DS/nnUNetPlans_3d_fullres
gpu_log_end "Dataset952 前處理第一段（$(wc -l < $IDS) 例，H100 重取樣＋10 CPU）rc=$RC"
echo ALLDONE rc=$RC
