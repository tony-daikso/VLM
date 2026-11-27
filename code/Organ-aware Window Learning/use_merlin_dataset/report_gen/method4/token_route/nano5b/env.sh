# Merlin method-4 token_route (X1/X2/X3): common nano5b environment, sourced by every sbatch in this folder.
# Layout on nano5b (all under the Tony folder):
#   $W = ROOT, mirrored from CT-rate /media/daikso/Tony/VLM/OWL/report_gen/m4/token_route/ (rsync, no dry_logs/logs):
#   $W/code/ (train_tr.py, train_{stage1,X1,X2,X3}.sh, infer_tr.py, m4lib/)   $W/data/ (train/val jsonl, layout, cue_gt)
#   $W/features/ (20,361 npz = 15,306 train + 5,055 val)   $W/tokenizer_lingshu/
#   $W/runs/    weights (S1/, X1/, X2/, X3/, bench_*)      $W/logs/  slurm + per-run logs, gpu_<job>.csv, cost.md
#   $W/sbatch/  this folder
# Test split: never copied, never read.
T=/work/u3254574/Tony
W=$T/VLM/OWL/report_gen/m4/token_route
PY=$T/envs/m4tr/bin/python                 # torch 2.9.1+cu126, transformers 5.19.0, peft 0.21.2, accelerate 1.15.0 (= Spark dry-run; torch 2.6 fails: meta-device import)
MODEL=$T/models/Lingshu-7B
CODE=$W/code
DATA=$W                                    # = ROOT given to the train scripts (data/ + features/)
RUNS=$W/runs
LOGS=$W/logs
export HF_HOME=$T/hf_home HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True   # less fragmentation without grad ckpt (allocator only)
mkdir -p $RUNS $LOGS
# GPU utilisation log: nvidia-smi every 30 s -> logs/gpu_<jobid>.csv; at the end GPU-h / NT$ / mean util per GPU -> logs/cost.md
gpu_log_start() {
  T_JOB0=$(date +%s)
  nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv,noheader,nounits -l 30 > $LOGS/gpu_${SLURM_JOB_ID}.csv &
  GPULOG_PID=$!
}
gpu_log_end() {   # $1 = purpose text
  kill $GPULOG_PID 2>/dev/null; wait $GPULOG_PID 2>/dev/null
  local el=$(( $(date +%s) - T_JOB0 )) ng=$(nvidia-smi -L | wc -l)
  local util=$(awk -F', ' '{s[$2]+=$3; n[$2]++; if ($4>m[$2]) m[$2]=$4} END {for (g in s) printf "GPU%s %.0f%% (max %d MiB) ", g, s[g]/n[g], m[g]}' $LOGS/gpu_${SLURM_JOB_ID}.csv)
  local gname=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
  local rate=25; case "$gname" in *H200*) rate=30;; esac
  local gh=$(awk -v e=$el -v n=$ng 'BEGIN{printf "%.3f", e/3600*n}') ntd=$(awk -v e=$el -v n=$ng -v r=$rate 'BEGIN{printf "%.1f", e/3600*n*r}')
  echo "| ${SLURM_JOB_ID} | $1 | ${SLURM_JOB_PARTITION} $gname | $ng | $(date -u -d @$el +%H:%M:%S) | $gh | $ntd | $util |" >> $LOGS/cost.md
  echo "JOBEND gpu_h=$gh ntd=$ntd util: $util"
}
# refuse to start before any GPU work if code / data / model / arm config are missing or the data contains a test split
precheck() {
  for f in $PY $MODEL/model-00004-of-00004.safetensors $CODE/train_tr.py $CODE/train_stage1.sh $DATA/data/train.jsonl $DATA/data/val.jsonl $W/sbatch/arms.sh; do
    [ -e "$f" ] || { echo "PRECHECK missing $f"; return 1; }
  done
  if grep -q 'TODO' $W/sbatch/arms.sh; then echo "PRECHECK arms.sh still has TODO lines"; return 1; fi
  local nf=$(ls $DATA/features | grep -c '\.npz$'); [ "$nf" = 20361 ] || { echo "PRECHECK features $nf != 20361 (rsync incomplete?)"; return 1; }
  if ls $DATA/data $DATA/features | grep -qi test; then echo "PRECHECK test files present under $DATA"; return 1; fi
  $PY -c "import json,sys; sys.exit(any(json.loads(l)['split'] not in ('train','val') for f in ('train','val') for l in open('$DATA/data/'+f+'.jsonl')))" || { echo 'PRECHECK non train/val rows'; return 1; }
  $PY -c "import torch, transformers, peft, accelerate; assert torch.cuda.is_available(); print('env ok', torch.__version__, transformers.__version__, peft.__version__, torch.cuda.get_device_name(0))" || return 1
}
