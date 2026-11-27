# nod5 C group: common nano5b environment (account u3254574, project MST113181), sourced by every nod5 extraction sbatch
W=/work/u3254574/Tony
D=$W/nod5
PY=$W/envs/nod5/bin/python                 # = envs/d117 pip versions: torch 2.6.0+cu124, nnunetv2 2.8.1, TotalSegmentator 2.18.0
export NE_OUT=$D/feats                     # outputs: feats/<tag>/cases/<id>.npz, feats/<tag>/logs/
export NE_CACHE=${NE_CACHE:-$D/ft_cache5}  # A group's 5 mm crop cache (C/ MC/ meta/, meta.already_5mm = true)
export NE_SPLIT=$D/lists/split_traindev_min.csv
export TOTALSEG_HOME_DIR=$W/nod5/ts_home_unused   # never download anything; the detector folder is given by NE_TASK
export D913_TASK=$W/weights/Dataset913_lung_nodules_ts/Dataset913_lung_nodules/nnUNetTrainer_MOSAIC_1k_QuarterLR_NoMirroring__nnUNetPlans__3d_fullres
export DET5OLD_TASK=$W/weights/det5mm_old/nnUNet_results/Dataset951_CTRATE5mmNod/nnUNetTrainer_D5FT__nnUNetResEncUNetLPlans__3d_fullres
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 BLOSC_NTHREADS=1
export D5_GPU_PP=1                         # nnU-Net resampling on the GPU (GPU-bound extraction)
mkdir -p $D/logs
# GPU utilisation log: nvidia-smi every 30 s -> logs/gpu_<jobid>.csv (col 3 = utilization.gpu); end: GPU-h / NT / mean util -> logs/cost.md
gpu_log_start() {
  T_JOB0=$(date +%s)
  nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv,noheader,nounits -l 30 > $D/logs/gpu_${SLURM_JOB_ID}.csv &
  GPULOG_PID=$!
}
gpu_log_end() {   # $1 = purpose text, $2 = number of cases done (optional -> GPU s per case)
  kill $GPULOG_PID 2>/dev/null; wait $GPULOG_PID 2>/dev/null
  local el=$(( $(date +%s) - T_JOB0 )) ng=$(nvidia-smi -L | wc -l)
  local util=$(awk -F', ' '{s[$2]+=$3; n[$2]++} END {for (g in s) printf "GPU%s %.0f%% ", g, s[g]/n[g]}' $D/logs/gpu_${SLURM_JOB_ID}.csv)
  local gname=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
  local rate=25; case "$gname" in *H200*) rate=30;; esac
  local gh=$(awk -v e=$el -v n=$ng 'BEGIN{printf "%.3f", e/3600*n}') ntd=$(awk -v e=$el -v n=$ng -v r=$rate 'BEGIN{printf "%.1f", e/3600*n*r}')
  local pc=""; [ -n "$2" ] && [ "$2" -gt 0 ] && pc=$(awk -v e=$el -v n=$ng -v c=$2 'BEGIN{printf "%.2f", e*n/c}')
  echo "| ${SLURM_JOB_ID} | $1 | ${SLURM_JOB_PARTITION} $gname | $ng | $(date -u -d @$el +%H:%M:%S) | $gh | $ntd | $util | ${pc} GPU-s/例 |" >> $D/logs/cost.md
  echo "JOBEND gpu_h=$gh ntd=$ntd util: $util gpu_s_per_case=${pc}"
}
# refuse to start (before any GPU work) unless every id has a 5 mm cache meta with already_5mm: true
precheck_cache() {   # $1 = ids file
  $PY - "$1" <<'PYEOF'
import json, os, sys
from pathlib import Path
C = Path(os.environ["NE_CACHE"])
ids = [l.strip() for l in open(sys.argv[1]) if l.strip()]
miss = [i for i in ids if not (C / "meta" / f"{i}.json").exists() or not (C / "C" / f"{i}.b2").exists() or not (C / "MC" / f"{i}.b2").exists()]
bad = [i for i in ids if i not in miss and json.loads((C / "meta" / f"{i}.json").read_text()).get("already_5mm") is not True]
print(f"precheck {C}: {len(ids)} ids, missing {len(miss)} {miss[:3]}, not-5mm {len(bad)} {bad[:3]}", flush=True)
sys.exit(1 if (miss or bad) else 0)
PYEOF
}
