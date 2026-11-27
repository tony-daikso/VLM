#!/bin/bash
#SBATCH -J ae_emb
#SBATCH -A MST113181
#SBATCH -p normal2,normal
#SBATCH --gres=gpu:1
#SBATCH -c 12
#SBATCH -t 02:00:00
#SBATCH -o /work/james128333/Tony/airway_emb_pilot/logs/slurm_%j.out
# airway_emb_pilot: Dataset117 embeddings for every staged pilot case not yet done (1 GPU; GPU-bound, CPU only unpacks).
W=/work/james128333/Tony
A=$W/airway_emb_pilot
PY=$W/envs/ctft/bin/python
export AE_DIR=$A AE_SPLIT=$A/lists/split_traindev_min.csv TOTALSEG_HOME_DIR=$W/nodule_enc/ts_home
export AE_TASK=$TOTALSEG_HOME_DIR/nnunet/results/Dataset117_lung_airways_arteries_veins_282subj/nnUNetTrainerSkeletonRecall__nnUNetPlans__3d_fullres
export nnUNet_raw=/tmp nnUNet_preprocessed=/tmp nnUNet_results=$TOTALSEG_HOME_DIR/nnunet/results
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 BLOSC_NTHREADS=2
T0=$(date +%s)
nvidia-smi --query-gpu=name,memory.total --format=csv
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv,noheader,nounits -l 30 > $A/logs/gpu_${SLURM_JOB_ID}.csv &
GL=$!
$PY $A/src/ae_extract.py --ids-file $A/lists/ids_pilot.txt --tag j${SLURM_JOB_ID} --io-workers 6 ${AE_LIMIT:+--limit $AE_LIMIT} > $A/logs/extract_${SLURM_JOB_ID}.log 2>&1 &
WP=$!
wait $WP          # only the worker (a bare wait would also wait for the nvidia-smi logger)
RC=$?
kill $GL 2>/dev/null; wait $GL 2>/dev/null
EL=$(( $(date +%s) - T0 )); NG=$(nvidia-smi -L | wc -l)
RATE=30; [ "$SLURM_JOB_PARTITION" = "normal" ] && RATE=25
UTIL=$(awk -F', ' '{s[$2]+=$3; n[$2]++} END {for (g in s) printf "GPU%s %.0f%% ", g, s[g]/n[g]}' $A/logs/gpu_${SLURM_JOB_ID}.csv)
GH=$(awk -v e=$EL -v n=$NG 'BEGIN{printf "%.3f", e/3600*n}'); NT=$(awk -v e=$EL -v n=$NG -v r=$RATE 'BEGIN{printf "%.1f", e/3600*n*r}')
NDONE=$(grep -c . $A/logs/log_j${SLURM_JOB_ID}.csv)
echo "| ${SLURM_JOB_ID} | Dataset117 embeddings, $((NDONE-1)) cases, rc=$RC | ${SLURM_JOB_PARTITION} | $NG | $(date -u -d @$EL +%H:%M:%S) | $GH | $NT | $UTIL |" >> $A/logs/cost.md
echo "JOBEND rc=$RC gpu_h=$GH ntd=$NT util: $UTIL"
