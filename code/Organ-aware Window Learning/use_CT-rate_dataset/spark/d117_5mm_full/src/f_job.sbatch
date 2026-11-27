#!/bin/bash
#SBATCH -J d117full
#SBATCH -A MST113181
#SBATCH -p normal
#SBATCH --gres=gpu:1
#SBATCH -c 12
#SBATCH -t 01:00:00
#SBATCH -o /work/u3254574/Tony/d117_5mm_full/logs/slurm_%j.out
# d117_5mm_full GPU extraction on nano5 (u3254574 / MST113181). usage: sbatch [-p dev -t 0:30:00] --export=ALL,LIST=nbench.txt,TAG=nbench f_job.sbatch
# input = crop5/<id>.npz (f_stage.crop of all5mm vol5 + 5 mm TS mask, packed on Spark/CT-rate); output -> out/
W=/work/u3254574/Tony
D=$W/d117_5mm_full
PY=$W/envs/d117/bin/python
export TOTALSEG_HOME_DIR=$W/ts_home OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 BLOSC_NTHREADS=1
export F_OUT=$D/out F_STAGEC=$D/crop5 F_SPLIT=$D/lists/split_traindev.csv F_PWALL=1 F_CHECK_X=${CHECK_X:-0}
export AE_TASK=$W/d117_5mm_ft/model_ft/Dataset117_ft5mm/nnUNetTrainerSkeletonRecall__nnUNetPlans__3d_fullres
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p $D/logs $F_OUT/logs
T0=$(date +%s)
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv,noheader,nounits -l 30 > $D/logs/gpu_${SLURM_JOB_ID}.csv &
GL=$!
top -b -d 60 -u u3254574 > $D/logs/top_${SLURM_JOB_ID}.txt &
TL=$!
cd $D/src
$PY -B f_extract.py --ids-file $D/lists/$LIST --tag $TAG --io-workers ${IOW:-4} ${CHECKPOOL:+--check-pool} ${STREAM:+--stream} &
P=$!
wait $P
RC=$?
kill $GL $TL 2>/dev/null
EL=$(( $(date +%s) - T0 ))
UT=$(awk -F', ' '{s+=$3;n++} END{if(n) printf "%.0f%% (n=%d)", s/n, n}' $D/logs/gpu_${SLURM_JOB_ID}.csv)
GH=$(awk -v e=$EL 'BEGIN{printf "%.3f", e/3600}')
NT=$(awk -v e=$EL 'BEGIN{printf "%.1f", e/3600*25}')
echo "| ${SLURM_JOB_ID} | f_extract $TAG rc=$RC | ${SLURM_JOB_PARTITION} H100 | 1 | $(date -u -d @$EL +%H:%M:%S) | $GH | $NT | $UT |" >> $D/logs/cost.md
echo "JOBEND rc=$RC gpu_h=$GH nt=$NT util=$UT"
