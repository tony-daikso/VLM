#!/bin/bash
# HoloCT-8B zero-shot yes/no scoring on CT-RATE dev (simulated 5 mm).
# 1 GPU by default.  For n GPUs:  sbatch --gres=gpu:n --cpus-per-task=$((12*n)) run_holoct.sbatch
# (one scoring process per GPU, --shard k --nshard n).  Resumable: just resubmit.
# Env paths below come from /work/u3254574/Tony/holoct/READY_ENV.json (override via env vars).
#SBATCH -J holoct_dev5mm
#SBATCH -A mst113181
#SBATCH -p normal2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --time=04:00:00
#SBATCH -o /work/u3254574/Tony/holoct/logs/holoct_dev5mm_%j.out
#SBATCH -e /work/u3254574/Tony/holoct/logs/holoct_dev5mm_%j.err

set -uo pipefail
R=${HOLOCT_ROOT:-/work/u3254574/Tony/holoct}
PY=${HOLOCT_PY:-$R/envs/holoct/bin/python}              # READY_ENV.json "python"
REPO=${HOLOCT_REPO:-$R/HoloCT}                          # READY_ENV.json "repo"
W=${HOLOCT_WEIGHTS:-$R/weights/HoloCT-8B}               # READY_ENV.json "weights"
CODE=${HOLOCT_CODE:-$R/code}
MANIFEST=${HOLOCT_MANIFEST:-$R/data_dev5mm/manifest.csv}
OUT=${HOLOCT_OUT:-$R/outputs/dev5mm_scores}
MODE=${HOLOCT_MODE:-kv}            # kv (fast, shared-prefix KV cache) | batched (env-agent validated path)
TEMPLATES=${HOLOCT_TEMPLATES:-holo_binary,ask_yn}
VERIFY=${HOLOCT_VERIFY:-3}         # first N cases of each shard: compare with sequential generate, abort if off
WORKERS=${HOLOCT_WORKERS:-4}
EXTRA=${HOLOCT_EXTRA:-}            # e.g. "--limit 20" for a pilot

export HF_HOME=$R/cache/hf PIP_CACHE_DIR=$R/cache/pip CONDA_PKGS_DIRS=$R/cache/conda_pkgs
export TMPDIR=$R/tmp XDG_CACHE_HOME=$R/cache/xdg HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-12}
J=${SLURM_JOB_ID:-local}
mkdir -p $R/logs $OUT $TMPDIR

NG=$(nvidia-smi -L | wc -l)
echo "host $(hostname) job $J gpus $NG cpus ${SLURM_CPUS_PER_TASK:-?} mode $MODE templates $TEMPLATES"
nvidia-smi
# GPU utilisation log (every 5 s) + CPU load log
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,utilization.memory,memory.used,power.draw \
  --format=csv -l 5 > $R/logs/nvsmi_holoct_$J.csv 2>&1 &
NV=$!
( while true; do echo "$(date +%T) $(cat /proc/loadavg)"; sleep 10; done ) > $R/logs/loadavg_holoct_$J.log 2>&1 &
LA=$!
trap 'kill $NV $LA 2>/dev/null' EXIT

PIDS=()
for ((k=0; k<NG; k++)); do
  CUDA_VISIBLE_DEVICES=$k OMP_NUM_THREADS=$(( ${SLURM_CPUS_PER_TASK:-12} / NG )) \
  $PY -u $CODE/holoct_score.py --manifest $MANIFEST --out_dir $OUT --repo $REPO --weights $W \
     --mode $MODE --templates $TEMPLATES --verify $VERIFY --workers $WORKERS \
     --shard $k --nshard $NG $EXTRA \
     > $R/logs/holoct_dev5mm_${J}_shard$k.log 2>&1 &
  PIDS+=($!)
done
RC=0
for p in "${PIDS[@]}"; do wait $p || RC=1; done
echo "scoring rc=$RC"
$PY $CODE/holoct_score.py --manifest $MANIFEST --out_dir $OUT --merge || true

# GPU utilisation summary
awk -F', ' 'NR>1 && $3 ~ /%/ {gsub(/ %/,"",$3); s+=$3; n++} END {if(n) printf "mean GPU util %.1f%% over %d samples\n", s/n, n}' \
  $R/logs/nvsmi_holoct_$J.csv
echo "elapsed ${SECONDS}s; GPU-hours = $NG x ${SECONDS}s / 3600 = $(awk -v n=$NG -v s=$SECONDS 'BEGIN{printf "%.3f", n*s/3600}')"
exit $RC
