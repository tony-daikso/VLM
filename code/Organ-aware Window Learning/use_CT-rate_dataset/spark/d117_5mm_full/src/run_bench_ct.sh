#!/bin/bash
cd /media/daikso/Tony/CT-rate/owl18/d117_5mm_full/src
export F_OUT=/media/daikso/Tony/CT-rate/owl18/d117_5mm_full/bench_3080 AE_TASK=/media/daikso/Tony/CT-rate/owl18/d117_5mm_ft/model_ft_copy/model_ft/Dataset117_ft5mm/nnUNetTrainerSkeletonRecall__nnUNetPlans__3d_fullres F_SPLIT=/media/daikso/Tony/CT-rate/owl18/d117_5mm_full/lists/split_traindev.csv F_PWALL=1 TOTALSEG_HOME_DIR=/media/daikso/Tony/CT-rate/owl18/d117_5mm_full/work/ts_home OMP_NUM_THREADS=4
mkdir -p $F_OUT/logs
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader,nounits -l 5 > $F_OUT/logs/gpu_bench.csv &
L=$!
~/miniconda3/envs/radar/bin/python -B f_extract.py --ids-file /media/daikso/Tony/CT-rate/owl18/d117_5mm_full/lists/bench_ct.txt --tag bench --check-pool --io-workers 2
kill $L
echo BENCH_END
