# det5mm common environment (sourced by every sbatch)
W=/work/james128333/Tony
D=$W/det5mm
PY=$W/envs/ctft/bin/python
export DET5=$D NE_OUT=$D NE_CACHE=$W/ctrate_ft/ft_cache NE_SPLIT=$D/lists/split_traindev_min.csv
export TOTALSEG_HOME_DIR=$W/nodule_enc/ts_home
export NE_TASK=$TOTALSEG_HOME_DIR/nnunet/results/Dataset913_lung_nodules/nnUNetTrainer_MOSAIC_1k_QuarterLR_NoMirroring__nnUNetPlans__3d_fullres
export nnUNet_raw=$D/nnUNet_raw nnUNet_preprocessed=$D/nnUNet_preprocessed nnUNet_results=$D/nnUNet_results
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 BLOSC_NTHREADS=1
# GPU utilisation log (coordinator 11-17): every job samples nvidia-smi every 30 s -> logs/gpu_<jobid>.csv
gpu_log_start() {
  T_JOB0=$(date +%s)
  nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv,noheader,nounits -l 30 > $D/logs/gpu_${SLURM_JOB_ID}.csv &
  GPULOG_PID=$!
}
# job end: stop the logger (own child pid), mean utilisation per GPU, GPU hours / NTD (30 NTD per GPU hour) -> logs/cost.md
gpu_log_end() {   # $1 = purpose text
  kill $GPULOG_PID 2>/dev/null; wait $GPULOG_PID 2>/dev/null
  local el=$(( $(date +%s) - T_JOB0 )) ng=$(nvidia-smi -L | wc -l)
  local util=$(awk -F', ' '{s[$2]+=$3; n[$2]++} END {for (g in s) printf "GPU%s %.0f%% ", g, s[g]/n[g]}' $D/logs/gpu_${SLURM_JOB_ID}.csv)
  local rate=30; [ "$SLURM_JOB_PARTITION" = "normal" ] && rate=25   # H100 25, H200 30 NT per GPU hour
  local gh=$(awk -v e=$el -v n=$ng 'BEGIN{printf "%.3f", e/3600*n}') ntd=$(awk -v e=$el -v n=$ng -v r=$rate 'BEGIN{printf "%.1f", e/3600*n*r}')
  echo "| ${SLURM_JOB_ID} | $1 | ${SLURM_JOB_PARTITION} | $ng | $(date -u -d @$el +%H:%M:%S)（job 內計時） | $gh | $ntd | $util |" >> $D/logs/cost.md
  echo "JOBEND gpu_h=$gh ntd=$ntd util: $util"
}
