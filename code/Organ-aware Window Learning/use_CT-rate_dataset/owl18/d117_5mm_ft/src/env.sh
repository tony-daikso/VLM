# d117_5mm_ft common nano5 environment (u3254574 / MST113181), sourced by every sbatch
W=/work/u3254574/Tony
D=$W/d117_5mm_ft
PY=$W/envs/d117/bin/python
export D1N=$D
export TOTALSEG_HOME_DIR=$W/ts_home
export TASK117=$W/ts_home/nnunet/results/Dataset117_lung_airways_arteries_veins_282subj/nnUNetTrainerSkeletonRecall__nnUNetPlans__3d_fullres
export nnUNet_raw=$D/nnUNet_raw nnUNet_preprocessed=$D/nnUNet_preprocessed nnUNet_results=$D/nnUNet_results
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 BLOSC_NTHREADS=1
mkdir -p $D/logs
# GPU utilisation log: nvidia-smi every 30 s -> logs/gpu_<jobid>.csv ; end: GPU-h / NT / mean util -> logs/cost.md
gpu_log_start() {
  T_JOB0=$(date +%s)
  nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv,noheader,nounits -l 30 > $D/logs/gpu_${SLURM_JOB_ID}.csv &
  GPULOG_PID=$!
}
gpu_log_end() {   # $1 = purpose text
  kill $GPULOG_PID 2>/dev/null; wait $GPULOG_PID 2>/dev/null
  local el=$(( $(date +%s) - T_JOB0 )) ng=$(nvidia-smi -L | wc -l)
  local util=$(awk -F', ' '{s[$2]+=$3; n[$2]++} END {for (g in s) printf "GPU%s %.0f%% ", g, s[g]/n[g]}' $D/logs/gpu_${SLURM_JOB_ID}.csv)
  local gname=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
  local rate=25; case "$gname" in *H200*) rate=30;; esac
  local gh=$(awk -v e=$el -v n=$ng 'BEGIN{printf "%.3f", e/3600*n}') ntd=$(awk -v e=$el -v n=$ng -v r=$rate 'BEGIN{printf "%.1f", e/3600*n*r}')
  echo "| ${SLURM_JOB_ID} | $1 | ${SLURM_JOB_PARTITION} $gname | $ng | $(date -u -d @$el +%H:%M:%S) | $gh | $ntd | $util |" >> $D/logs/cost.md
  echo "JOBEND gpu_h=$gh ntd=$ntd util: $util"
}
