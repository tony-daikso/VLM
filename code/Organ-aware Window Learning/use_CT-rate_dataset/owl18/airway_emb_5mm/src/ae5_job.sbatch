#!/bin/bash
#SBATCH -J ae5_emb
#SBATCH -A MST113181
#SBATCH -p normal2,normal
#SBATCH --gres=gpu:1
#SBATCH -c 12
#SBATCH -t 03:30:00
#SBATCH -o /work/james128333/Tony/airway_emb_5mm/logs/slurm_%j.out
# airway_emb_5mm: Dataset117 on SIMULATED 5 mm input (1 GPU).  Pass 1: thin-slice QC reference for 50 QC cases (stagethin ->
# emb_thin / seg_thin; segmentation-degradation check only).  Pass 2: 5 mm-sim for the 3,567 pilot ids (stage5 -> emb5 / seg5),
# streaming newly relayed cases until logs/TRANSFER_DONE.  ae5_extract.py asserts the 5 mm-sim record on every stage5 case.
W=/work/james128333/Tony
A=$W/airway_emb_5mm
PY=$W/envs/ctft/bin/python
export AE_DIR=$A AE_SPLIT=$W/airway_emb_pilot/lists/split_traindev_min.csv TOTALSEG_HOME_DIR=$W/nodule_enc/ts_home
export AE_TASK=$TOTALSEG_HOME_DIR/nnunet/results/Dataset117_lung_airways_arteries_veins_282subj/nnUNetTrainerSkeletonRecall__nnUNetPlans__3d_fullres
export nnUNet_raw=/tmp nnUNet_preprocessed=/tmp nnUNet_results=$TOTALSEG_HOME_DIR/nnunet/results
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 BLOSC_NTHREADS=2
T0=$(date +%s)
nvidia-smi --query-gpu=name,memory.total --format=csv
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv,noheader,nounits -l 30 > $A/logs/gpu_${SLURM_JOB_ID}.csv &
GL=$!
RC1=0
if [ -z "$AE_SKIP_THIN" ]; then
  for i in $(seq 1 40); do [ $(ls $A/stagethin 2>/dev/null | grep -c '\.npz$') -ge 50 ] && break; sleep 15; done
  AE_MODE=thin AE_STAGE=stagethin AE_EMB=emb_thin AE_SEG=seg_thin $PY $A/src/ae5_extract.py --ids-file $A/lists/ids_qc50.txt \
      --tag thin${SLURM_JOB_ID} --io-workers 6 > $A/logs/extract_thin_${SLURM_JOB_ID}.log 2>&1 &
  WP=$!
  wait $WP; RC1=$?
fi
AE_MODE=5mm AE_STAGE=stage5 AE_EMB=emb5 AE_SEG=seg5 $PY $A/src/ae5_extract.py --ids-file $A/lists/ids_order.txt \
    --tag s5${SLURM_JOB_ID} --io-workers 6 --stream --max-idle ${AE_MAX_IDLE:-900} ${AE_LIMIT:+--limit $AE_LIMIT} > $A/logs/extract_5mm_${SLURM_JOB_ID}.log 2>&1 &
WP=$!
wait $WP          # only the worker (a bare wait would also wait for the nvidia-smi logger)
RC=$?
kill $GL 2>/dev/null; wait $GL 2>/dev/null
EL=$(( $(date +%s) - T0 )); NG=$(nvidia-smi -L | wc -l)
RATE=30; [ "$SLURM_JOB_PARTITION" = "normal" ] && RATE=25
UTIL=$(awk -F', ' '{s[$2]+=$3; n[$2]++} END {for (g in s) printf "GPU%s %.0f%% ", g, s[g]/n[g]}' $A/logs/gpu_${SLURM_JOB_ID}.csv)
GH=$(awk -v e=$EL -v n=$NG 'BEGIN{printf "%.3f", e/3600*n}'); NT=$(awk -v e=$EL -v n=$NG -v r=$RATE 'BEGIN{printf "%.1f", e/3600*n*r}')
N5=$(( $(grep -c . $A/logs/log_s5${SLURM_JOB_ID}.csv 2>/dev/null || echo 1) - 1 )); NT_=$(( $(grep -c . $A/logs/log_thin${SLURM_JOB_ID}.csv 2>/dev/null || echo 1) - 1 ))
echo "| ${SLURM_JOB_ID} | Dataset117 5mm-sim ${N5} cases + thin QC ${NT_}, rc=$RC1/$RC | ${SLURM_JOB_PARTITION} | $NG | $(date -u -d @$EL +%H:%M:%S) | $GH | $NT | $UTIL |" >> $A/logs/cost.md
echo "JOBEND rc=$RC1/$RC gpu_h=$GH ntd=$NT util: $UTIL"
