# Merlin method-4 token_route on taipei1 (Slurm p01, H100): common environment, sourced by every sbatch in this folder.
# ROOT layout (all under the Tony folder): data/ data_W/ data_Z/ features/ tokenizer_lingshu/ models/Lingshu-7B runs/ logs/ env/
#   code dirs copied from the local token_route/: code_Y1/ code_T/ code_W/ (+ DECODE.json), sbatch/ = this folder
# Test split: never copied, never read.
ROOT=${ROOT:-/mnt/home/tony.tu/Tony/merlin_m4}
W=$ROOT                                   # same meaning as $W in the nano5b scripts (code_W etc. resolve against it)
VENV_ACTIVATE=${VENV_ACTIVATE:-"source $ROOT/env/m4tr/bin/activate"}   # to be decided by the env agent
eval "$VENV_ACTIVATE"
PY=${PY:-python}                           # python of the activated venv (torch 2.9.1+cu126, transformers 5.19.0, peft 0.21.2, accelerate 1.15.0 = nano5b env)
MODEL=$ROOT/models/Lingshu-7B
DATA=$ROOT                                 # = --root given to the train/infer scripts (data/ + features/)
RUNS=$ROOT/runs
LOGS=$ROOT/logs
export HF_HOME=$ROOT/hf_home HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p $RUNS $LOGS
NGPU=${NGPU:-1}
# Multi-GPU (single node, 1-8 cards): train_tr.py runs under torchrun when NGPU>1 (see MULTIGPU.md). Request the cards at submit
# time as well:  sbatch --gres=gpu:h100:$N --export=ALL,NGPU=$N ...   (default NGPU=1 = plain single process, as before).
# infer scripts stay single-process (use NGPU=1 for eval jobs). LAUNCH = how to start train_tr.py (--standalone picks a free
# rendezvous port itself). NW = DataLoader workers per rank (16 CPUs shared by all ranks; raise sbatch -c for more).
if [ "$NGPU" -gt 1 ] 2>/dev/null; then
  LAUNCH="$PY -m torch.distributed.run --standalone --nproc_per_node=$NGPU"
else
  LAUNCH="$PY"
fi
NW=${NW:-$(( NGPU > 1 ? 16 / NGPU : 8 ))}
require_gpus() {   # fail early if fewer GPUs are visible than NGPU
  local v=$(nvidia-smi -L | wc -l)
  if [ "$v" -lt "$NGPU" ]; then echo "NGPU=$NGPU but only $v GPU(s) visible; submit with --gres=gpu:h100:$NGPU"; return 1; fi
}
require_1gpu() { [ "$NGPU" = 1 ] || { echo "this step is single-process (NGPU=$NGPU); use NGPU=1"; return 1; }; }
# GPU utilisation log (all visible GPUs, one csv row per GPU per sample): nvidia-smi every ${GPU_LOG_INT:-30} s -> logs/gpu_<jobid>.csv; at the end GPU-h + mean util -> logs/gpu_hours.md
gpu_log_start() {
  T_JOB0=$(date +%s)
  nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv,noheader,nounits -l ${GPU_LOG_INT:-30} > $LOGS/gpu_${SLURM_JOB_ID}.csv &
  GPULOG_PID=$!
}
gpu_log_end() {   # $1 = purpose text
  kill $GPULOG_PID 2>/dev/null; wait $GPULOG_PID 2>/dev/null
  # GPU-h = wall hours x ALLOCATED cards (Slurm gres; falls back to visible cards), so multi-GPU jobs count x N
  local el=$(( $(date +%s) - T_JOB0 )) ng=${SLURM_GPUS_ON_NODE:-$(nvidia-smi -L | wc -l)}
  local util=$(awk -F', ' '{s[$2]+=$3; n[$2]++; if ($4>m[$2]) m[$2]=$4; t+=$3; c++} END {for (g in s) printf "GPU%s %.0f%% (max %d MiB) ", g, s[g]/n[g], m[g]; if (c) printf "| mean %.0f%%", t/c}' $LOGS/gpu_${SLURM_JOB_ID}.csv)
  local gname=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
  local gh=$(awk -v e=$el -v n=$ng 'BEGIN{printf "%.3f", e/3600*n}')
  echo "| ${SLURM_JOB_ID} | $1 | ${SLURM_JOB_PARTITION} $gname | $ng | $(date -u -d @$el +%H:%M:%S) | $gh | $util |" >> $LOGS/gpu_hours.md
  echo "JOBEND gpu_h=$gh util: $util"
}
# refuse to start if code / data / model are missing or data contains a test split. args: extra required files
precheck() {
  for f in $MODEL/model-00004-of-00004.safetensors $DATA/data/train.jsonl $DATA/data/val.jsonl "$@"; do
    [ -e "$f" ] || { echo "PRECHECK missing $f"; return 1; }
  done
  local nf=$(ls $DATA/features | grep -c '\.npz$'); [ "$nf" = 20361 ] || { echo "PRECHECK features $nf != 20361 (copy incomplete?)"; return 1; }
  if ls $DATA/data $DATA/features $DATA/data_W $DATA/data_Z 2>/dev/null | grep -qi test; then echo "PRECHECK test files present under $DATA"; return 1; fi
  $PY -c "import json,sys; sys.exit(any(json.loads(l)['split'] not in ('train','val') for f in ('train','val') for l in open('$DATA/data/'+f+'.jsonl')))" || { echo 'PRECHECK non train/val rows'; return 1; }
  $PY -c "import torch, transformers, peft, accelerate; assert torch.cuda.is_available(); print('env ok', torch.__version__, transformers.__version__, peft.__version__, torch.cuda.get_device_name(0))" || return 1
}
