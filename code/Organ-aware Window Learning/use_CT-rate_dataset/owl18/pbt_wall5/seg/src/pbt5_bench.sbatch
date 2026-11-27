#!/bin/bash
#SBATCH -J pbt5_bm
#SBATCH -A MST113181
#SBATCH -p normal2
#SBATCH --gres=gpu:1
#SBATCH -c 12
#SBATCH -t 00:18:00
#SBATCH -o /work/james128333/Tony/pbt_wall5/seg/logs/slurm_%j.out
# pbt_wall5 seg: ONE 1-GPU benchmark (H200, time cap 18 min = <= 9 NT) of pbt5_extract.py (= ae5_extract) on 5 mm-sim stage
# cases relayed from CT-rate.  nvidia-smi -l 30 logged; cost row appended to logs/cost.md.  NOT the full run.
W=/work/james128333/Tony
A=$W/pbt_wall5/seg
PY=$W/envs/ctft/bin/python
export AE_DIR=$A AE_SPLIT=$A/lists/split_traindev_min.csv TOTALSEG_HOME_DIR=$W/nodule_enc/ts_home AE_MODE=5mm
export AE_TASK=$TOTALSEG_HOME_DIR/nnunet/results/Dataset117_lung_airways_arteries_veins_282subj/nnUNetTrainerSkeletonRecall__nnUNetPlans__3d_fullres
export nnUNet_raw=/tmp nnUNet_preprocessed=/tmp nnUNet_results=$TOTALSEG_HOME_DIR/nnunet/results
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 BLOSC_NTHREADS=2
T0=$(date +%s)
nvidia-smi --query-gpu=name,memory.total --format=csv
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv,noheader,nounits -l 30 > $A/logs/gpu_${SLURM_JOB_ID}.csv &
GL=$!
$PY $A/src/pbt5_extract.py --ids-file $A/lists/bench.txt --tag bm${SLURM_JOB_ID} --io-workers 6 > $A/logs/extract_bm_${SLURM_JOB_ID}.log 2>&1 &
WP=$!
wait $WP          # only the worker (a bare wait would also wait for the nvidia-smi logger)
RC=$?
kill $GL 2>/dev/null; wait $GL 2>/dev/null
EL=$(( $(date +%s) - T0 )); NG=$(nvidia-smi -L | wc -l)
RATE=30; [ "$SLURM_JOB_PARTITION" = "normal" ] && RATE=25
UTIL=$(awk -F', ' '{s[$2]+=$3; n[$2]++} END {for (g in s) printf "GPU%s %.0f%% ", g, s[g]/n[g]}' $A/logs/gpu_${SLURM_JOB_ID}.csv)
GH=$(awk -v e=$EL -v n=$NG 'BEGIN{printf "%.3f", e/3600*n}'); NT=$(awk -v e=$EL -v n=$NG -v r=$RATE 'BEGIN{printf "%.1f", e/3600*n*r}')
N=$(( $(grep -c . $A/logs/log_bm${SLURM_JOB_ID}.csv 2>/dev/null || echo 1) - 1 ))
echo "| ${SLURM_JOB_ID} | pbt5 Dataset117 5mm-sim benchmark ${N} cases, rc=$RC | ${SLURM_JOB_PARTITION} | $NG | $(date -u -d @$EL +%H:%M:%S) | $GH | $NT | $UTIL |" >> $A/logs/cost.md
echo "JOBEND rc=$RC gpu_h=$GH nt=$NT util: $UTIL elapsed=$EL"
