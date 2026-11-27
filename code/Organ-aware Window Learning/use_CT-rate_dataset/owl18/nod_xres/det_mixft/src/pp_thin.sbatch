#!/bin/bash
#SBATCH -J mx_pp_thin
#SBATCH -A MST113181
#SBATCH -p normal
#SBATCH --gres=gpu:1
#SBATCH -c 12
#SBATCH -t 01:30:00
#SBATCH -o /work/u3254574/Tony/nod_xres/det_mixft/logs/slurm_%j.out
# det5mix data job: Dataset953 init (952 plans / fingerprint), preprocess the 5,000 <id>_thin copies (det5v2's own
# preprocessing code, H100 resampling + 10 CPU workers), symlink the 952 <id>_c5 files, write the paired split.
# Same shape as det5v2's pp_c5_stage1/2 jobs (those took 15 + 12.5 min for 2,774 + 2,226 cases). Resumable.
source /work/u3254574/Tony/nod_xres/det_mixft/src/env_mx.sh
export GPULOG_S=10 NOD5_PP_DEVICE=cuda
gpu_log_start
nvidia-smi --query-gpu=name,memory.total --format=csv
$PY $D/src/mx_setup.py --init || { gpu_log_end "det5mix 前處理：init 失敗"; exit 1; }
date; $PY $D/src/mx_build_thin.py --ids-file $D/lists/batch1_5k_ids.txt --workers 10 --tag pp_thin; RC=$?; date
du -sh $nnUNet_preprocessed/$NOD5_DS/nnUNetPlans_3d_fullres
$PY $D/src/mx_setup.py --splits; RC2=$?
gpu_log_end "det5mix 薄切副本前處理＋splits rc=$RC/$RC2"
echo ALLDONE rc=$RC splits_rc=$RC2
[ $RC = 0 ] && [ $RC2 = 0 ]
