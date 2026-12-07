#!/bin/bash
#SBATCH -J m4tr_Wev
#SBATCH -p p01
#SBATCH -x cnode2-001
#SBATCH --gres=gpu:h100:1
#SBATCH -c 8
#SBATCH -o /mnt/home/tony.tu/Tony/merlin_m4/logs/W/slurm_%j.out
# W evaluation for one run dir (RUN = W1 | W2 | Z1 | Z2; weights $RUNS/$RUN/best), val only (generation / QA outputs; the
# text scoring by Qwen runs elsewhere, see README):
#   QA (infer_qa_checkB.py): held-out val (data_Z/heldout_val_questions.jsonl), trained val600 (data_Z/qa_val600_trained.jsonl),
#   presence val600 (data_W/presence_val600_questions.jsonl); modes via MODES / PMODES ('+' separated)
#   val600 greedy report ($REPORT=1): infer_tr.py -> infer/val600/$RUN/gen_val600_greedy.jsonl
# Existing output files are never overwritten (a mode whose output exists is skipped). Single GPU.
# usage: sbatch --export=ALL,RUN=W1,REPORT=1 W_eval.sbatch
mkdir -p /mnt/home/tony.tu/Tony/merlin_m4/logs/W
source /mnt/home/tony.tu/Tony/merlin_m4/sbatch/env.sh
require_1gpu || exit 1
CODE=$W/code_W; cd $CODE
: ${RUN:?RUN}
MODES=${MODES:-orig+nocue+shufall+shufimg_nocue}; MODES=${MODES//+/,}
PMODES=${PMODES:-nocue+shufimg_nocue}; PMODES=${PMODES//+/,}
Q=$W/infer/qa/$RUN; mkdir -p $Q
precheck $CODE/infer_qa_checkB.py $RUNS/$RUN/best $W/data_Z/heldout_val_questions.jsonl $W/data_Z/qa_val600_trained.jsonl $W/data_W/presence_val600_questions.jsonl || exit 1
gpu_log_start
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
keep() {  # $1 prefix, $2 modes -> modes whose output does not exist yet
  local out=() m; for m in ${2//,/ }; do [ -s $1_$m.jsonl ] || out+=($m); done; local IFS=,; echo "${out[*]}"
}
for spec in heldout:$W/data_Z/heldout_val_questions.jsonl:heldout_val:$MODES trained:$W/data_Z/qa_val600_trained.jsonl:trained_val600:$MODES presence:$W/data_W/presence_val600_questions.jsonl:presence_val600:$PMODES; do
  IFS=: read name qf pre ms <<< "$spec"
  todo=$(keep $Q/$pre $ms)
  [ -z "$todo" ] && { echo "[qa] $name: all modes exist"; continue; }
  echo "[qa] $name modes $todo start $(date)"
  timeout 50m $PY infer_qa_checkB.py --llm $MODEL --run $RUNS/$RUN/best --root $DATA --no-cudnn-sdp --batch 32 \
    --shuffle-seed 20261126 --modes $todo --job $name=$qf:$Q/$pre >> $Q/W_eval.log 2>&1
  echo "[qa] $name rc $? $(date)"
done
if [ -n "$REPORT" ]; then
  O=$W/infer/val600/$RUN; mkdir -p $O
  if [ -s $O/gen_val600_greedy.jsonl ]; then echo "[infer] exists"; else
    echo "[infer] start $(date)"
    $PY infer_tr.py --llm $MODEL --run $RUNS/$RUN/best --root $DATA --data $DATA/data/val600.jsonl --batch 32 --num-workers 4 \
       --no-cudnn-sdp --decode-grid "greedy:1:0" --out $O/gen_val600_{name}.jsonl > $O/infer.log 2>&1
    echo "[infer] rc $? $(date)"; wc -l $O/gen_val600_*.jsonl
  fi
fi
wc -l $Q/*.jsonl | tail -20
gpu_log_end "m4 token_route W eval: $RUN QA ($MODES / presence $PMODES)${REPORT:+ + val600 greedy report}"
echo ALLDONE
