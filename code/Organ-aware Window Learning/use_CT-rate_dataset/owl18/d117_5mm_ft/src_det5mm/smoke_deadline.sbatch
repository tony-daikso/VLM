#!/bin/bash
#SBATCH -J d5_smk2
#SBATCH -A MST113181
#SBATCH -p dev
#SBATCH --gres=gpu:1
#SBATCH -c 12
#SBATCH -t 00:20:00
#SBATCH -o /work/james128333/Tony/det5mm/logs/slurm_%j.out
# exercise the budget/deadline code path (epoch 3 recompute, deadline stop, progress rows, checkpoint) on the 5-case smoke data
source /work/james128333/Tony/det5mm/src/env.sh
gpu_log_start
S=$D/smoke; rm -rf $S/res $S/logs/train_progress.csv $S/logs/progress.md
export DET5=$S nnUNet_preprocessed=$S/pre nnUNet_results=$S/res
export nnUNet_n_proc_DA=10 nnUNet_compile=true D5_JOB_START=$T_JOB0 D5_MAX_EPOCHS=8 D5_MIN_EPOCHS=1 D5_SAVE_EVERY=2
export D5_DEADLINE=$(( $(date +%s) + 270 ))
$PY $D/src/s5_train.py; RC=$?
echo "RC=$RC"; cat $S/logs/train_progress.csv; cat $S/logs/progress.md
cat $S/res/Dataset951_CTRATE5mmNod/*/fold_0/d5_epochs.json; ls $S/res/Dataset951_CTRATE5mmNod/*/fold_0/
grep -E "D5:|Epoch time" $S/res/Dataset951_CTRATE5mmNod/*/fold_0/training_log*.txt
gpu_log_end "dev 煙霧測試：deadline 程式路徑"
echo ALLDONE
