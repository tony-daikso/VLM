#!/bin/bash
#SBATCH -J nenc_t10
#SBATCH -A MST113181
#SBATCH -p dev
#SBATCH --gres=gpu:1
#SBATCH -c 12
#SBATCH -t 00:30:00
#SBATCH -o /work/james128333/Tony/nodule_enc/logs/slurm_%j.out
set -e
W=/work/james128333/Tony
export NE_OUT=$W/nodule_enc NE_CACHE=$W/ctrate_ft/ft_cache NE_SPLIT=/nonexistent
export TOTALSEG_HOME_DIR=$W/nodule_enc/ts_home
export NE_TASK=$TOTALSEG_HOME_DIR/nnunet/results/Dataset913_lung_nodules/nnUNetTrainer_MOSAIC_1k_QuarterLR_NoMirroring__nnUNetPlans__3d_fullres
export nnUNet_raw=/tmp nnUNet_preprocessed=/tmp nnUNet_results=$TOTALSEG_HOME_DIR/nnunet/results OMP_NUM_THREADS=1
nvidia-smi --query-gpu=name,memory.total --format=csv
$W/envs/ctft/bin/python $W/nodule_enc/src/nenc_extract.py --ids-file $W/nodule_enc/logs/ids_t10.txt --tag t5test --thick 5 --workers 10 --post-workers 2 2>&1 | grep -v Warn
