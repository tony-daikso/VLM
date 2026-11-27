#!/bin/bash
#SBATCH -J m4tr_Wev
#SBATCH -A MST113181
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH -o /work/u3254574/Tony/VLM/OWL/report_gen/m4/token_route/logs/W/slurm_%j.out
# W evaluation for one run dir (RUN = W1 | W2 | Z1 | Z2; weights $RUNS/$RUN/best):
#   QA (infer_qa_checkB.py: batch 32, left pad, greedy, max_new_tokens 48, --no-cudnn-sdp, donor derangement seed 20261126)
#     held-out full val (data_Z/heldout_val_questions.jsonl, 1,763) and trained val600 (data_Z/qa_val600_trained.jsonl,
#     1,799): modes $MODES (default orig,nocue,shufall,shufimg_nocue)
#     presence val600 (data_W/presence_val600_questions.jsonl, balanced 14-disease yes/no): modes $PMODES (nocue,shufimg_nocue)
#   val600 report generation, greedy only ($REPORT=1): infer_tr.py -> infer/val600/$RUN/gen_val600_greedy.jsonl
# Outputs: infer/qa/$RUN/{heldout_val,trained_val600,presence_val600}_<mode>.jsonl (new names only; existing files of
# Z1 / Z2 are never overwritten: a mode whose output exists is skipped). Foreground only.
# usage: sbatch -p dev -t 01:00:00 --exclude=hgpn05 --export=ALL,RUN=W1,REPORT=1 W_eval.sbatch
source /work/u3254574/Tony/VLM/OWL/report_gen/m4/token_route/sbatch/env.sh
CODE=$W/code_W; cd $CODE
: ${RUN:?RUN}
MODES=${MODES:-orig+nocue+shufall+shufimg_nocue}; MODES=${MODES//+/,}   # '+' separated (sbatch --export splits on ',')
PMODES=${PMODES:-nocue+shufimg_nocue}; PMODES=${PMODES//+/,}
Q=$W/infer/qa/$RUN; mkdir -p $Q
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
