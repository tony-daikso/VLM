# nod_xres det_mixft: det5mix feature extraction on nano5b (cells 5, 6). Sourced by bench_infer.sbatch / extract_infer_4gpu.sbatch.
# THIN side = det_infer's extractor unchanged (det_infer/src/xres_extract.py, guard: cache NOT already_5mm, --thick 0) on the
#   shared data_thin (owl18/ft_cache C/MC/meta, thick 0 = the same thin input as cells 1/3).
# 5 MM side = nod5's extractor unchanged (nod5/src/n5_extract.py, guard: cache already_5mm, --thick 0) on nod5/ft_cache5 (C5)
#   = the same 5 mm input as cells 2/4.
# Rows: det_infer/lists/train_ids.txt (15,420 train ∩ rest_clean, the same rows as cells 1-4). Train only.
W=/work/u3254574/Tony
X=$W/nod_xres
D=$X/det_mixft
PY=$W/envs/nod5/bin/python
IDS=$X/det_infer/lists/train_ids.txt
export MX_TASK=$D/nnUNet_results/Dataset953_CTRATEmixThinC5Nod/nnUNetTrainer_D5FT__nnUNetResEncUNetLPlans__3d_fullres
export NE_TASK=$MX_TASK N5_TRAINER_FALLBACK=nnUNetTrainerNoMirroring
export TOTALSEG_HOME_DIR=$D/ts_home_unused
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 BLOSC_NTHREADS=1
export D5_GPU_PP=1
mkdir -p $D/logs $D/lists
set_side() {   # $1 = thin | c5 -> extractor, cache, split, output, tag
  case "$1" in
    thin) EXE=$X/det_infer/src/xres_extract.py; export NE_CACHE=$X/data_thin NE_SPLIT=$X/det_infer/lists/split_train_min.csv \
            NE_OUT=$D/feats_thin; TAG=det5mix_thin ;;
    c5)   EXE=$W/nod5/src/n5_extract.py; export NE_CACHE=$W/nod5/ft_cache5 NE_SPLIT=$W/nod5/lists/split_traindev_min.csv \
            NE_OUT=$D/feats_c5; TAG=det5mix_c5 ;;
    *) echo "side must be thin or c5"; return 2 ;;
  esac
  mkdir -p $NE_OUT
}
precheck() {   # $1 = ids file, $2 = side. checkpoint present; thin: data_thin/READY; every id train_*, files present, right cache kind
  [ -f $MX_TASK/fold_0/checkpoint_final.pth ] || { echo "det5mix checkpoint_final missing"; return 1; }
  [ -f $MX_TASK/plans.json ] && [ -f $MX_TASK/dataset.json ] || { echo "plans/dataset.json missing in $MX_TASK"; return 1; }
  [ "$2" = thin ] && { [ -f $NE_CACHE/READY ] || { echo "data_thin/READY missing (transfer not finished)"; return 1; }; }
  $PY - "$1" "$2" <<'PYEOF'
import json, os, sys
from pathlib import Path
C = Path(os.environ["NE_CACHE"]); side = sys.argv[2]
ids = [l.strip() for l in open(sys.argv[1]) if l.strip()]
bad = [i for i in ids if not i.startswith("train_")]
miss = [i for i in ids if not all((C / d / f"{i}{e}").exists() for d, e in (("meta", ".json"), ("C", ".b2"), ("MC", ".b2")))]
kind = [i for i in ids if i not in miss and (json.loads((C / "meta" / f"{i}.json").read_text()).get("already_5mm") is True) != (side == "c5")]
print(f"precheck {side} {C}: {len(ids)} ids, not-train {len(bad)}, missing {len(miss)} {miss[:3]}, wrong cache kind {len(kind)}", flush=True)
sys.exit(1 if (bad or miss or kind) else 0)
PYEOF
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
  local util5=$(awk -F', ' 'NR>30 {s[$2]+=$3; n[$2]++} END {for (g in s) printf "GPU%s %.0f%% ", g, s[g]/n[g]}' $D/logs/gpu_${SLURM_JOB_ID}.csv)
  local gname=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
  local rate=25; case "$gname" in *H200*) rate=30;; esac
  local gh=$(awk -v e=$el -v n=$ng 'BEGIN{printf "%.3f", e/3600*n}') ntd=$(awk -v e=$el -v n=$ng -v r=$rate 'BEGIN{printf "%.1f", e/3600*n*r}')
  local pc=""; [ -n "$2" ] && [ "$2" -gt 0 ] && pc=$(awk -v e=$el -v n=$ng -v c=$2 'BEGIN{printf "%.2f", e*n/c}')
  echo "| ${SLURM_JOB_ID} | $1 | ${SLURM_JOB_PARTITION} $gname | $ng | $(date -u -d @$el +%H:%M:%S) | $gh | $ntd | 全程 $util；5 分鐘後 $util5 | ${pc} GPU-s/例 |" >> $D/logs/cost.md
  echo "JOBEND gpu_h=$gh ntd=$ntd util: $util util(after 5 min): $util5 gpu_s_per_case=${pc}"
}
