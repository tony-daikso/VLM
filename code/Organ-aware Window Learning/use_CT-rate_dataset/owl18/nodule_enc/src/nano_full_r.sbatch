#!/bin/bash
#SBATCH -J nenc_full_r
#SBATCH -A MST113181
#SBATCH -p normal2,normal
#SBATCH --gres=gpu:4
#SBATCH -c 48
#SBATCH -t 02:30:00
#SBATCH -o /work/james128333/Tony/nodule_enc/logs/slurm_%j.out
W=/work/james128333/Tony
export NE_OUT=$W/nodule_enc NE_CACHE=$W/ctrate_ft/ft_cache NE_SPLIT=$W/nodule_enc/logs/split_traindev_min.csv
export TOTALSEG_HOME_DIR=$W/nodule_enc/ts_home
export NE_TASK=$TOTALSEG_HOME_DIR/nnunet/results/Dataset913_lung_nodules/nnUNetTrainer_MOSAIC_1k_QuarterLR_NoMirroring__nnUNetPlans__3d_fullres
export nnUNet_raw=/tmp nnUNet_preprocessed=/tmp nnUNet_results=$TOTALSEG_HOME_DIR/nnunet/results OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 BLOSC_NTHREADS=1
nvidia-smi --query-gpu=name,memory.total --format=csv
for g in 0 1 2 3; do 
  CUDA_VISIBLE_DEVICES=$g $W/envs/ctft/bin/python $W/nodule_enc/src/nenc_extract.py --ids-file $W/nodule_enc/logs/ids_full_r$g.txt \
    --tag full_r$g --thick 5 --workers 10 --post-workers 2 > $W/nodule_enc/logs/full_r$g.log 2>&1 &
done
wait
echo ALLDONE $(date)
