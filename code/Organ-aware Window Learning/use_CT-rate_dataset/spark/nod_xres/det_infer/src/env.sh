# nod_xres det_infer (B group): nano5b environment for the THIN-input cells (1, 3) of the cross-resolution comparison.
# Thin input is allowed ONLY for this comparison (user 11-26). Inputs: shared data_thin (train 15,420 only).
W=/work/u3254574/Tony
X=$W/nod_xres
D=$X/det_infer
PY=$W/envs/nod5/bin/python                 # torch 2.6.0+cu124, nnunetv2 2.8.1, TotalSegmentator 2.18.0 (= nod5 env)
export NE_OUT=$D/feats_thin                # outputs: feats_thin/<tag>/cases/<id>.npz, feats_thin/<tag>/logs/
export NE_CACHE=$X/data_thin               # owl18/ft_cache thin C/ MC/ meta/ (train ids only)
export NE_SPLIT=$D/lists/split_train_min.csv
export TOTALSEG_HOME_DIR=$D/ts_home_unused # never download; detector folder = NE_TASK
export D913_TASK=$W/weights/Dataset913_lung_nodules_ts/Dataset913_lung_nodules/nnUNetTrainer_MOSAIC_1k_QuarterLR_NoMirroring__nnUNetPlans__3d_fullres
export DET5V2_TASK=$W/nod5/det5mm_ft/nnUNet_results/Dataset952_CTRATE5mmC5Nod/nnUNetTrainer_D5FT__nnUNetResEncUNetLPlans__3d_fullres
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 BLOSC_NTHREADS=1
export D5_GPU_PP=1
mkdir -p $D/logs
set_det() {   # $1 = d913 | det5v2 -> NE_TASK, TAG, expected md5
  case "$1" in
    d913)   export NE_TASK=$D913_TASK; unset N5_TRAINER_FALLBACK; TAG=d913_thin; MD5=331a0e29fcfc3805fc76d84704e6cd57 ;;
    det5v2) export NE_TASK=$DET5V2_TASK N5_TRAINER_FALLBACK=nnUNetTrainerNoMirroring; TAG=det5v2_thin; MD5=ade2fdbf5cec5552c06d8d4dabd4f13a ;;
    *) echo "detector must be d913 or det5v2"; return 2 ;;
  esac
  local m=$(md5sum $NE_TASK/fold_0/checkpoint_final.pth | cut -d' ' -f1)
  [ "$m" = "$MD5" ] || { echo "checkpoint md5 $m != expected $MD5 ($1)"; return 2; }
}
gpu_log_start() {
  T_JOB0=$(date +%s)
  nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv,noheader,nounits -l 10 > $D/logs/gpu_${SLURM_JOB_ID}.csv &
  GPULOG_PID=$!
}
gpu_log_end() {   # $1 = purpose, $2 = cases done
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
precheck_thin() {   # $1 = ids file: data_thin READY, every id present, train_* only, meta NOT already_5mm
  [ -f $NE_CACHE/READY ] || { echo "data_thin/READY missing (transfer not finished)"; return 1; }
  $PY - "$1" <<'PYEOF'
import json, os, sys
from pathlib import Path
C = Path(os.environ["NE_CACHE"])
ids = [l.strip() for l in open(sys.argv[1]) if l.strip()]
tr = set(l.strip() for l in open(C / "train_ids.txt") if l.strip())
out = [i for i in ids if i not in tr or not i.startswith("train_")]
miss = [i for i in ids if not all((C / d / f"{i}{e}").exists() for d, e in (("meta", ".json"), ("C", ".b2"), ("MC", ".b2")))]
five = [i for i in ids if i not in miss and json.loads((C / "meta" / f"{i}.json").read_text()).get("already_5mm") is True]
print(f"precheck {C}: {len(ids)} ids, not-train {len(out)}, missing {len(miss)} {miss[:3]}, 5mm-cache {len(five)}", flush=True)
sys.exit(1 if (out or miss or five) else 0)
PYEOF
}
