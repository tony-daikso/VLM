#!/bin/bash
# HoloCT-8B zero-shot scoring, CT-RATE dev, ORIGINAL THIN input (cross-resolution check vs the 11-23 5 mm run, job 492647).
# Same code/env/weights/args as run_holoct.sbatch (kv, holo_binary+ask_yn, 36 q, verify 3, workers 4->5; 12 CPU (normal2 limit)) except:
# MANIFEST / OUT / LIMIT from env, --exclude=hgpn05, CUDA precheck.  1 GPU.
#   benchmark: sbatch --export=ALL,MANIFEST=$R/data_devthin/manifest_00.csv,OUT=$R/outputs/devthin_bench,LIMIT=20 run_holoct_thin.sbatch
#   batch b  : sbatch --export=ALL,MANIFEST=$R/data_devthin/manifest_batch<b>.csv,OUT=$R/outputs/devthin_scores run_holoct_thin.sbatch
#SBATCH -J holoct_devthin
#SBATCH -A mst113181
#SBATCH -p normal2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --exclude=hgpn05
#SBATCH --time=03:00:00
#SBATCH -o /work/u3254574/Tony/holoct/logs/holoct_devthin_%j.out
#SBATCH -e /work/u3254574/Tony/holoct/logs/holoct_devthin_%j.err
set -uo pipefail
R=/work/u3254574/Tony/holoct
PY=$R/envs/holoct/bin/python; REPO=$R/HoloCT; W=$R/weights/HoloCT-8B; CODE=$R/code
: "${MANIFEST:?set MANIFEST}"; : "${OUT:?set OUT}"
EXTRA=""; [ -n "${LIMIT:-}" ] && EXTRA="--limit $LIMIT"
export HF_HOME=$R/cache/hf TMPDIR=$R/tmp HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=12 HOLOCT_WORKERS=5
J=${SLURM_JOB_ID:-local}; mkdir -p $R/logs $OUT $TMPDIR
echo "host $(hostname) job $J manifest $MANIFEST out $OUT limit ${LIMIT:-none}"; nvidia-smi
$PY -c "import torch; assert torch.cuda.is_available(); x=torch.ones(1024,1024,device='cuda'); print('CUDA OK', torch.cuda.get_device_name(0), float((x@x).sum()))" || { echo "CUDA precheck failed"; exit 2; }
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,utilization.memory,memory.used,power.draw --format=csv -l 5 > $R/logs/nvsmi_holoct_thin_$J.csv 2>&1 &
NV=$!
( while true; do echo "$(date +%T) $(cat /proc/loadavg)"; sleep 10; done ) > $R/logs/loadavg_holoct_thin_$J.log 2>&1 &
LA=$!
trap 'kill $NV $LA 2>/dev/null' EXIT
CUDA_VISIBLE_DEVICES=0 $PY -u $CODE/holoct_score.py --manifest $MANIFEST --out_dir $OUT --repo $REPO --weights $W \
   --mode kv --templates holo_binary,ask_yn --verify 3 --workers 5 --shard 0 --nshard 1 $EXTRA > $R/logs/holoct_devthin_${J}.log 2>&1
RC=$?; echo "scoring rc=$RC"
$PY $CODE/holoct_score.py --manifest $MANIFEST --out_dir $OUT --merge || true
awk -F', ' 'NR>1 && $3 ~ /%/ {gsub(/ %/,"",$3); s+=$3; n++} END {if(n) printf "mean GPU util %.1f%% over %d samples\n", s/n, n}' $R/logs/nvsmi_holoct_thin_$J.csv
echo "elapsed ${SECONDS}s; GPU-hours = $(awk -v s=$SECONDS 'BEGIN{printf "%.3f", s/3600}')"
exit $RC
