F=$HOME/Desktop/Tony/d117_5mm_full
SRC=$F/src
PY=$HOME/Desktop/Tony/radar_env/bin/python
export F_OUT=$F/out F_SPLIT=$F/lists/split_traindev.csv F_PWALL=1 F_CHECK_X=0
export F_STAGEC=$F/r3big/crop5
export F_VOL5=$HOME/Desktop/Tony/all5mm/vol5 F_MASK5=$HOME/Desktop/Tony/nod5/masks5
export AE_TASK=$F/model_ft/Dataset117_ft5mm/nnUNetTrainerSkeletonRecall__nnUNetPlans__3d_fullres
export TOTALSEG_HOME_DIR=$F/work/ts_home OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
