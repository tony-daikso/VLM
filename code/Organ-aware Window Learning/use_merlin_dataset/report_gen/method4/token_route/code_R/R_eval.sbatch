#!/bin/bash
#SBATCH -J m4tr_Rev
#SBATCH -A MST113181
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH -o /work/u3254574/Tony/VLM/OWL/report_gen/m4/token_route/logs/R/slurm_%j.out
# R evaluation for one run dir (RUN = R1 | R0; weights $RUNS/$RUN/best), same scripts / settings as W_eval.sbatch:
#   QA (infer_qa_checkB.py: batch 32, left pad, greedy, max_new_tokens 48, --no-cudnn-sdp, donor derangement seed 20261126)
#     held-out full val (data_Z/heldout_val_questions.jsonl, 1,763): modes $MODES (orig,nocue,shufall,shufimg_nocue)
#     trained val600 (data_Z/qa_val600_trained.jsonl, 1,799): modes $TMODES (nocue,shufimg_nocue)
#     presence val600 (data_W/presence_val600_questions.jsonl): modes $PMODES (nocue,shufimg_nocue)
#   report-level logp gap (rgap_eval.py, val600 reference reports, no cue / no measurements, donor seed 20261127) for
#     every run in $GAP ('+' separated, e.g. R0+W1) -> logs/R/rgap_<run>.json
#   val600 report generation, greedy ($REPORT=1): infer_tr.py -> infer/val600/$RUN/gen_val600_greedy.jsonl
# Existing outputs are skipped. Foreground only.
# usage: sbatch -p dev -t 01:30:00 --exclude=hgpn05 --export=ALL,RUN=R1,REPORT=1,GAP=R1 R_eval.sbatch
source /work/u3254574/Tony/VLM/OWL/report_gen/m4/token_route/sbatch/env.sh
CODE=$W/code_R; cd $CODE
: ${RUN:?RUN}
MODES=${MODES:-orig+nocue+shufall+shufimg_nocue}; MODES=${MODES//+/,}   # '+' separated (sbatch --export splits on ',')
TMODES=${TMODES:-nocue+shufimg_nocue}; TMODES=${TMODES//+/,}
PMODES=${PMODES:-nocue+shufimg_nocue}; PMODES=${PMODES//+/,}
Q=$W/infer/qa/$RUN; mkdir -p $Q $LOGS/R
gpu_log_start
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
keep() {  # $1 prefix, $2 modes -> modes whose output does not exist yet
  local out=() m; for m in ${2//,/ }; do [ -s $1_$m.jsonl ] || out+=($m); done; local IFS=,; echo "${out[*]}"
}
for g in ${GAP//+/ }; do
  [ -s $LOGS/R/rgap_$g.json ] && { echo "[gap] $g exists"; continue; }
  echo "[gap] $g start $(date)"
  timeout 20m $PY rgap_eval.py --llm $MODEL --run $RUNS/$g/best --root $DATA --data $DATA/data/val600.jsonl --no-cudnn-sdp \
    --batch 8 --out $LOGS/R/rgap_$g.json > $LOGS/R/rgap_$g.log 2>&1
  echo "[gap] $g rc $? $(date)"
done
if [ -z "$GAPONLY" ]; then
for spec in heldout:$W/data_Z/heldout_val_questions.jsonl:heldout_val:$MODES trained:$W/data_Z/qa_val600_trained.jsonl:trained_val600:$TMODES presence:$W/data_W/presence_val600_questions.jsonl:presence_val600:$PMODES; do
  IFS=: read name qf pre ms <<< "$spec"
  todo=$(keep $Q/$pre $ms)
  [ -z "$todo" ] && { echo "[qa] $name: all modes exist"; continue; }
  echo "[qa] $name modes $todo start $(date)"
  timeout 50m $PY infer_qa_checkB.py --llm $MODEL --run $RUNS/$RUN/best --root $DATA --no-cudnn-sdp --batch 32 \
    --shuffle-seed 20261126 --modes $todo --job $name=$qf:$Q/$pre >> $Q/R_eval.log 2>&1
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
fi
gpu_log_end "m4 token_route R eval: ${GAPONLY:+gap only }$RUN${GAPONLY:- QA (heldout $MODES / trained $TMODES / presence $PMODES)${REPORT:+ + val600 greedy report}}${GAP:+ + rgap $GAP}"
echo ALLDONE
