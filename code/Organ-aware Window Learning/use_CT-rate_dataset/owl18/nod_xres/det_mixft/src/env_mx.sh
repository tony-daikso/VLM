# nod_xres det_mixft (det5mix) environment on nano5b; = nod5/det5mm_ft/src/env_nano5b.sh (md5 edfe64ab) with D / dataset changed.
# Paths of the env and the Dataset913 weights are provided by the C group -> override with NOD5_PY / NOD5_913 if they differ.
W=/work/u3254574/Tony
D=$W/nod_xres/det_mixft
PY=${NOD5_PY:-$W/envs/nod5/bin/python}
export DET5=$D MX_DIR=$D NOD5_DS=Dataset953_CTRATEmixThinC5Nod NOD5_O=$W/nod5 NOD5_FT=$D
export NE_TASK=${NOD5_913:-$W/weights/Dataset913_lung_nodules_ts/Dataset913_lung_nodules/nnUNetTrainer_MOSAIC_1k_QuarterLR_NoMirroring__nnUNetPlans__3d_fullres}
export nnUNet_raw=$D/nnUNet_raw nnUNet_preprocessed=$D/nnUNet_preprocessed nnUNet_results=${NOD5_RESULTS:-$D/nnUNet_results}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 BLOSC_NTHREADS=1
mkdir -p $D/logs $nnUNet_raw $nnUNet_results
# fail fast (seconds, no CPU work): env, 913 checkpoint, preprocessed dataset + splits all present
preflight() {
  [ -x "$PY" ] || { echo "PREFLIGHT: python not found: $PY"; return 1; }
  [ -f "$NE_TASK/fold_0/checkpoint_final.pth" ] || { echo "PREFLIGHT: 913 checkpoint missing: $NE_TASK/fold_0/checkpoint_final.pth"; return 1; }
  $PY - <<PYEOF || return 1
import json, os, sys
from importlib.metadata import version
pre = os.path.join(os.environ["nnUNet_preprocessed"], os.environ["NOD5_DS"])
for f in ("nnUNetResEncUNetLPlans.json", "dataset.json", "dataset_fingerprint.json", "splits_final.json"):
    assert os.path.isfile(os.path.join(pre, f)), f"missing {f}"
sp = json.load(open(os.path.join(pre, "splits_final.json")))[0]
pp = os.path.join(pre, "nnUNetPlans_3d_fullres")
have = set(os.listdir(pp))
miss = [k for k in sp["train"] + sp["val"] for s in (".b2nd", "_seg.b2nd", ".pkl") if k + s not in have]
print(f"PREFLIGHT nnunetv2 {version('nnunetv2')} torch {version('torch')}; train {len(sp['train'])} val {len(sp['val'])}; missing files {len(miss)} {miss[:3]}")
sys.exit(1 if miss or not version("nnunetv2").startswith("2.8") else 0)
PYEOF
}
# GPU utilisation log: nvidia-smi every $GPULOG_S s -> logs/gpu_<jobid>.csv (columns: timestamp, index, utilization.gpu, memory.used)
gpu_log_start() {
  T_JOB0=$(date +%s)
  nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv,noheader,nounits -l ${GPULOG_S:-30} > $D/logs/gpu_${SLURM_JOB_ID}.csv &
  GPULOG_PID=$!
}
# job end: stop the logger (own child pid only), mean utilisation (column 3) per GPU overall and after the first 5 min,
# GPU hours / NT (H100 normal 25 NT per GPU hour) -> logs/cost.md
gpu_log_end() {   # $1 = purpose text
  kill $GPULOG_PID 2>/dev/null; wait $GPULOG_PID 2>/dev/null
  local el=$(( $(date +%s) - T_JOB0 )) ng=$(nvidia-smi -L | wc -l)
  local f=$D/logs/gpu_${SLURM_JOB_ID}.csv skip=$(( 300 / ${GPULOG_S:-30} ))
  local util=$(awk -F', ' '{s[$2]+=$3; n[$2]++} END {for (g in s) printf "GPU%s %.0f%% ", g, s[g]/n[g]}' $f)
  local util5=$(awk -F', ' -v k=$skip 'NR>k {s[$2]+=$3; n[$2]++} END {for (g in s) printf "GPU%s %.0f%% ", g, s[g]/n[g]}' $f)
  local rate=25; [ "$SLURM_JOB_PARTITION" != "normal" ] && rate=30
  local gh=$(awk -v e=$el -v n=$ng 'BEGIN{printf "%.3f", e/3600*n}') ntd=$(awk -v e=$el -v n=$ng -v r=$rate 'BEGIN{printf "%.1f", e/3600*n*r}')
  echo "| ${SLURM_JOB_ID} | $1 | ${SLURM_JOB_PARTITION} | $ng | $(date -u -d @$el +%H:%M:%S) | $gh | $ntd | 全程 $util；5 分鐘後 $util5 |" >> $D/logs/cost.md
  echo "JOBEND gpu_h=$gh ntd=$ntd util(all): $util util(after 5 min): $util5"
}
