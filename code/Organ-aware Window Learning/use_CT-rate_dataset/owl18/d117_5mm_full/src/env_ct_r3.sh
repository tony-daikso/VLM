F=/media/daikso/Tony/CT-rate/owl18/d117_5mm_full
SRC=$F/src
PY=$HOME/miniconda3/envs/radar/bin/python
export F_OUT=$F/out F_SPLIT=$F/lists/split_traindev.csv F_PWALL=1 F_CHECK_X=0 F_MAXVOX=44000000
export F_STAGEC=$F/work/r3/crop5
export F_VOL5=/media/daikso/Tony/CT-rate/owl18/all5mm/vol5 F_MASK5=/media/daikso/Tony/CT-rate/owl18/all5mm/features/masks
export AE_TASK=/media/daikso/Tony/CT-rate/owl18/d117_5mm_ft/model_ft_copy/model_ft/Dataset117_ft5mm/nnUNetTrainerSkeletonRecall__nnUNetPlans__3d_fullres
export TOTALSEG_HOME_DIR=$F/work/ts_home OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
