#!/bin/bash
#SBATCH -J d117full
#SBATCH -A MST113181
#SBATCH -p normal
#SBATCH --gres=gpu:2
#SBATCH -c 24
#SBATCH -t 06:30:00
#SBATCH -o /work/u3254574/Tony/d117_5mm_full/logs/slurm_%j.out
# d117_5mm_full production on nano5: ONE job, 2 x H100, one f_extract process per GPU on interleaved halves of lists/nano_all.txt.
# input crop5/<id>.npz streamed from Spark (f_pack on Spark / CT-rate); outputs out/.  Time limit caps the cost (2 x 6.5 h x 25 NT).
W=/work/u3254574/Tony
D=$W/d117_5mm_full
PY=$W/envs/d117/bin/python
export TOTALSEG_HOME_DIR=$W/ts_home OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 BLOSC_NTHREADS=1
export F_OUT=$D/out F_STAGEC=$D/crop5 F_SPLIT=$D/lists/split_traindev.csv F_PWALL=1 F_CHECK_X=0
export AE_TASK=$W/d117_5mm_ft/model_ft/Dataset117_ft5mm/nnUNetTrainerSkeletonRecall__nnUNetPlans__3d_fullres
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p $D/logs $F_OUT/logs; rm -f $F_OUT/logs/QUANT_FINISH
T0=$(date +%s)
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv,noheader,nounits -l 30 > $D/logs/gpu_${SLURM_JOB_ID}.csv &
GL=$!
top -b -d 120 -u u3254574 | grep --line-buffered "^%Cpu" > $D/logs/top_${SLURM_JOB_ID}.txt &
TL=$!
cd $D/src
awk 'NR%2==1' $D/lists/nano_all.txt > $D/lists/nano_g0.txt
awk 'NR%2==0' $D/lists/nano_all.txt > $D/lists/nano_g1.txt
CUDA_VISIBLE_DEVICES=0 $PY -B f_extract.py --ids-file $D/lists/nano_g0.txt --tag nano_g0 --io-workers 4 > $D/logs/ext_g0_${SLURM_JOB_ID}.log 2>&1 &
P0=$!
CUDA_VISIBLE_DEVICES=1 $PY -B f_extract.py --ids-file $D/lists/nano_g1.txt --tag nano_g1 --io-workers 4 > $D/logs/ext_g1_${SLURM_JOB_ID}.log 2>&1 &
P1=$!
cat $D/lists/nano_g0.txt $D/lists/nano_g1.txt > $D/lists/nano_quant.txt
$PY -B f_quant.py --ids-file $D/lists/nano_quant.txt --workers 12 --wait nano_g0,nano_g1 > $D/logs/quant_${SLURM_JOB_ID}.log 2>&1 &
PQ=$!
wait $P0; R0=$?
wait $P1; R1=$?
touch $F_OUT/logs/QUANT_FINISH          # quant: one last pass, then exit; never let it hold the GPUs > 15 min
for i in $(seq 1 90); do kill -0 $PQ 2>/dev/null || break; sleep 10; done
kill $PQ 2>/dev/null
kill $GL $TL 2>/dev/null
EL=$(( $(date +%s) - T0 ))
UT=$(awk -F', ' '{s[$2]+=$3;n[$2]++} END{for (g in s) printf "GPU%s %.0f%% ", g, s[g]/n[g]}' $D/logs/gpu_${SLURM_JOB_ID}.csv)
GH=$(awk -v e=$EL 'BEGIN{printf "%.3f", e/3600*2}')
NT=$(awk -v e=$EL 'BEGIN{printf "%.1f", e/3600*2*25}')
echo "| ${SLURM_JOB_ID} | f_extract production 2xH100 rc=$R0/$R1 | ${SLURM_JOB_PARTITION} H100 | 2 | $(date -u -d @$EL +%H:%M:%S) | $GH | $NT | $UT |" >> $D/logs/cost.md
echo "JOBEND rc=$R0/$R1 gpu_h=$GH nt=$NT util=$UT"
