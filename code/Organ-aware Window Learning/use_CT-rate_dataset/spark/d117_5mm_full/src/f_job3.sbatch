#!/bin/bash
#SBATCH -J d117r2
#SBATCH -A MST113181
#SBATCH -p normal
#SBATCH --gres=gpu:2
#SBATCH -c 24
#SBATCH -o /work/u3254574/Tony/d117_5mm_full/logs/slurm_%j.out
# d117_5mm_full round 2 on nano5: ONE job, 2 x H100, = f_job2.sbatch with list lists/nano_r2.txt (remaining pilot cases first, then
# big cases and retries).  Time limit (-t on the sbatch line) = (350 - NT used) / 25 / 2 h.  Self-stop: STOP_<tag> touched
# LIM_S - 240 s after start so f_extract ends cleanly (current case finished) before the limit; in-job quant gets <= 2 min after
# extraction, the rest of the quant is done on CT-rate / Spark CPU.  Packs were all staged in crop5/ before submission.
W=/work/u3254574/Tony
D=$W/d117_5mm_full
PY=$W/envs/d117/bin/python
export TOTALSEG_HOME_DIR=$W/ts_home OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 BLOSC_NTHREADS=1
export F_OUT=$D/out F_STAGEC=$D/crop5 F_SPLIT=$D/lists/split_traindev.csv F_PWALL=1 F_CHECK_X=0
export AE_TASK=$W/d117_5mm_ft/model_ft/Dataset117_ft5mm/nnUNetTrainerSkeletonRecall__nnUNetPlans__3d_fullres
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p $D/logs $F_OUT/logs; rm -f $F_OUT/logs/QUANT_FINISH $F_OUT/STOP_nano_r2_g0 $F_OUT/STOP_nano_r2_g1
T0=$(date +%s)
: ${LIM_S:?LIM_S not set}
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv,noheader,nounits -l 30 > $D/logs/gpu_${SLURM_JOB_ID}.csv &
GL=$!
top -b -d 120 -u u3254574 | grep --line-buffered "^%Cpu" > $D/logs/top_${SLURM_JOB_ID}.txt &
TL=$!
( sleep $(( LIM_S - 240 )); touch $F_OUT/STOP_nano_r2_g0 $F_OUT/STOP_nano_r2_g1 ) &
SL=$!
cd $D/src
awk 'NR%2==1' $D/lists/nano_r2.txt > $D/lists/nano_r2_g0.txt
awk 'NR%2==0' $D/lists/nano_r2.txt > $D/lists/nano_r2_g1.txt
CUDA_VISIBLE_DEVICES=0 $PY -B f_extract.py --ids-file $D/lists/nano_r2_g0.txt --tag nano_r2_g0 --io-workers 4 > $D/logs/ext_r2_g0_${SLURM_JOB_ID}.log 2>&1 &
P0=$!
CUDA_VISIBLE_DEVICES=1 $PY -B f_extract.py --ids-file $D/lists/nano_r2_g1.txt --tag nano_r2_g1 --io-workers 4 > $D/logs/ext_r2_g1_${SLURM_JOB_ID}.log 2>&1 &
P1=$!
$PY -B f_quant.py --ids-file $D/lists/nano_r2.txt --workers 12 --wait nano_r2_g0,nano_r2_g1 > $D/logs/quant_r2_${SLURM_JOB_ID}.log 2>&1 &
PQ=$!
wait $P0; R0=$?
wait $P1; R1=$?
touch $F_OUT/logs/QUANT_FINISH
for i in $(seq 1 12); do kill -0 $PQ 2>/dev/null || break; sleep 10; done
kill $PQ $SL 2>/dev/null
kill $GL $TL 2>/dev/null
EL=$(( $(date +%s) - T0 ))
UT=$(awk -F', ' '{s[$2]+=$3;n[$2]++} END{for (g in s) printf "GPU%s %.0f%% ", g, s[g]/n[g]}' $D/logs/gpu_${SLURM_JOB_ID}.csv)
GH=$(awk -v e=$EL 'BEGIN{printf "%.3f", e/3600*2}')
NT=$(awk -v e=$EL 'BEGIN{printf "%.1f", e/3600*2*25}')
echo "| ${SLURM_JOB_ID} | f_extract round 2 2xH100 rc=$R0/$R1 | ${SLURM_JOB_PARTITION} H100 | 2 | $(date -u -d @$EL +%H:%M:%S) | $GH | $NT | $UT |" >> $D/logs/cost.md
echo "JOBEND rc=$R0/$R1 gpu_h=$GH nt=$NT util=$UT"
