#!/bin/bash
#SBATCH -J d5_train
#SBATCH -A MST113181
#SBATCH -p normal2,normal
#SBATCH --gres=gpu:1
#SBATCH -c 12
#SBATCH -t 04:45:00
#SBATCH -o /work/james128333/Tony/det5mm/logs/slurm_%j.out
# steps 2-5 in one 1-GPU job: clean + simulate + GPU-preprocess batch1_5k (10,000 inputs), then fine-tune Dataset913.
# Resumable: rerun skips built cases and continues from checkpoint_latest.
source /work/james128333/Tony/det5mm/src/env.sh
source $D/src/clean_params.env
gpu_log_start
nvidia-smi --query-gpu=name,memory.total --format=csv
$PY $D/src/s4_setup.py || exit 1
date; $PY $D/src/s2_build.py --ids-file $D/lists/batch1_5k_ids.txt --workers 11 --tag b1; date
if [ ! -f $D/logs/DONE_build_b1.json ]; then echo "build incomplete"; gpu_log_end "建置（未完成）"; exit 1; fi
du -sh $nnUNet_preprocessed/Dataset951_CTRATE5mmNod/nnUNetPlans_3d_fullres
export nnUNet_n_proc_DA=${D5_DA:-10} nnUNet_compile=true D5_JOB_START=$T_JOB0 D5_NGPU=1 D5_MAX_EPOCHS=200 D5_MIN_EPOCHS=50
export D5_DEADLINE=${D5_DEADLINE:-$(( $(date +%s) + 3 * 3600 + 900 ))} D5_SPENT_BEFORE_NTD=${D5_SPENT_BEFORE_NTD:-186}
date; $PY $D/src/s5_train.py; date
gpu_log_end "建置＋微調（1×GPU）"
echo ALLDONE
