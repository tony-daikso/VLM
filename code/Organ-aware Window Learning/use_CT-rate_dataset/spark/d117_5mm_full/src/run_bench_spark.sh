#!/bin/bash
F=$HOME/Desktop/Tony/d117_5mm_full
cd $F/src
export F_OUT=$F/bench_gb10 AE_TASK=$F/model_ft/Dataset117_ft5mm/nnUNetTrainerSkeletonRecall__nnUNetPlans__3d_fullres F_SPLIT=$F/lists/split_traindev.csv F_PWALL=1 TOTALSEG_HOME_DIR=$F/work/ts_home OMP_NUM_THREADS=4 F_VOL5=$HOME/Desktop/Tony/all5mm/vol5 F_MASK5=$HOME/Desktop/Tony/nod5/masks5
mkdir -p $F_OUT/logs $F/work
nvidia-smi --query-gpu=timestamp,utilization.gpu --format=csv,noheader,nounits -l 5 > $F_OUT/logs/gpu_bench.csv &
L=$!
$HOME/Desktop/Tony/radar_env/bin/python -B f_extract.py --ids-file $F/lists/bench_spark.txt --tag bench --check-pool --io-workers 2
kill $L
echo BENCH_END
