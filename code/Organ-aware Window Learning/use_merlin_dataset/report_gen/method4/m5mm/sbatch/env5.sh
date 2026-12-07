# Merlin 5 mm redo on taipei1: common environment, sourced by every sbatch / helper in this folder.
# Layout (DESIGN.md 4.1): $M5/{code,envs,ts_home,lists,vol5,ts5,owl5,units5,feat5,oof5,method1_5,m4_5mm,token_route,logs}
# Test split: never copied, never read.  No credential of any kind is used or stored by these scripts (the raw-CT download, which needs a credential kept
# only on taipei1 in a mode-600 file, is NOT part of this folder).
M5=${M5:-/mnt/home/tony.tu/Tony/merlin_m4}; export M5 M5_ROOT=$M5
CODE=$M5/code
export M5_MWSRC=$CODE/mw_exp/src                 # mw_exp code snapshot (src/*.py + *.yaml)
export M5_A5SRC=$CODE/all5mm_src                 # a5_prep.py (CT-RATE, used only for load_vol5)
SRC5=$CODE/m5mm/src                              # this repo folder's src/ (copied by 00_setup.sh --sync)
RU=$CODE/mw_exp/outputs_final/region_units/scripts
ANA=$CODE/mw_exp/outputs_final
CFG=$M5/config/config_5mm_merlin.yaml
TS=$M5/ts_home/nnunet/results/Dataset297_TotalSegmentator_total_3mm_1559subj/nnUNetTrainer_4000epochs_NoMirroring__nnUNetPlans__3d_fullres
LISTS=$M5/lists; LOGS=$M5/logs
NSHARD=${NSHARD:-40}; export NSHARD
# python venv: TO BE SET by the environment agent / user (torch + nnunetv2 + TotalSegmentator + blosc2 + nibabel + scipy + pandas + pyyaml).
# Example:  export VENV_ACTIVATE="source /mnt/home/tony.tu/Tony/merlin_m4/envs/m5/bin/activate"   or the CT-RATE ctft env (read-only)
if [ -z "${VENV_ACTIVATE:-}" ]; then echo "ENV5: VENV_ACTIVATE is not set (TODO: python env on taipei1)"; exit 90; fi
eval "$VENV_ACTIVATE"
PY=${PY:-python}
export TOTALSEG_HOME_DIR=$M5/ts_home nnUNet_raw=/tmp nnUNet_preprocessed=/tmp nnUNet_results=$M5/ts_home/nnunet/results
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2} MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 BLOSC_NTHREADS=2 PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export MW_ROOT=$CODE/mw_exp                      # read by ru_extract / nu_extract / rlq_extract (sys.path + windows.yaml default)
unset GS6_SEG                                    # 1.5 mm gallbladder re-segmentation is thin-derived: must never be set
mkdir -p $LOGS
# per-array-task ids: $LOGS/ids/shard_<i>of<N>.txt  ($1 = optional K for sub-shards j/K -> shard_<i>of<N>_k<j>.txt)
mk_shard() {
  local i=${SLURM_ARRAY_TASK_ID:?not an array task}; mkdir -p $LOGS/ids
  $PY $SRC5/shard_ids.py --ids $LISTS/ids_trval.txt --shard $i/$NSHARD --out $LOGS/ids/shard_${i}of${NSHARD}.txt
}
SHARD_IDS() { echo $LOGS/ids/shard_${SLURM_ARRAY_TASK_ID}of${NSHARD}.txt; }
# GPU utilisation log (nvidia-smi every 30 s -> logs/gpu_<tag>_<jobid>_<task>.csv; end: GPU-h + mean util appended to logs/gpu_hours.md)
gpu_log_start() {
  T_JOB0=$(date +%s); GPUTAG=${1:-job}
  nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv,noheader,nounits -l ${GPU_LOG_INT:-30} \
    > $LOGS/gpu_${GPUTAG}_${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID:-0}.csv &
  GPULOG_PID=$!
}
gpu_log_end() {   # $1 = purpose text
  kill $GPULOG_PID 2>/dev/null; wait $GPULOG_PID 2>/dev/null
  local f=$LOGS/gpu_${GPUTAG}_${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID:-0}.csv
  local el=$(( $(date +%s) - T_JOB0 )) ng=${SLURM_GPUS_ON_NODE:-$(nvidia-smi -L | wc -l)}
  local util=$(awk -F', ' '{t+=$3; c++} END {if (c) printf "mean %.0f%%", t/c}' $f)
  local gh=$(awk -v e=$el -v n=$ng 'BEGIN{printf "%.3f", e/3600*n}')
  echo "| ${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID:-0} | $1 | ${SLURM_JOB_PARTITION} | $ng | $(date -u -d @$el +%H:%M:%S) | $gh | $util |" >> $LOGS/gpu_hours.md
  echo "JOBEND gpu_h=$gh util: $util"
}
