#!/bin/bash
#SBATCH -J m4tr_Tgen
#SBATCH -A MST113181
#SBATCH -p normal
#SBATCH --gres=gpu:1
#SBATCH -c 12
#SBATCH -t 01:00:00
#SBATCH -o /work/u3254574/Tony/VLM/OWL/report_gen/m4/token_route/logs/slurm_%j.out
# Two-step generation, step 2 on 1 H100: Y1 (runs/Y1/best) writes the val600 report after a FORCED "Abnormal units:"
# prefix (code_T/infer_prefix.py), greedy + DECODE.json (no_repeat_ngram_size 8), max_new_tokens 800 (as Y1).
#   ARMS (default "T1 T2"): T1 = list from Y1's aux heads, T2 = list from Y2's aux heads (code_T/calib_list.py),
#   O = oracle list (check of the forced-prefix path; greedy only).
# Outputs infer/val600/<arm>/gen_val600_{greedy,dec}.jsonl (+ *_r.jsonl = tag_repair), infer.log. Val only.
source /work/u3254574/Tony/VLM/OWL/report_gen/m4/token_route/sbatch/env.sh
precheck || exit 1
ARMS=${ARMS:-"T1 T2"}
gpu_log_start
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
for A in $ARMS; do
  O=$W/infer/val600/$A; mkdir -p $O
  case $A in O) P=$W/infer/calibT/prefix_oracle_val600.jsonl; G="greedy:1:0";;
             *) P=$O/prefix_${A}_val600.jsonl; G="greedy:1:0,dec:1.0:8";; esac
  [ -s $P ] || { echo "missing $P"; continue; }
  cp $W/DECODE.json $O/DECODE_used.json
  echo "[$A] start $(date) prefix $P grid $G"
  $PY $W/code_T/infer_prefix.py --code $W/code_Y1 --llm $MODEL --run $RUNS/Y1/best --root $DATA \
      --data $DATA/data/val600.jsonl --prefix $P --decode-grid "$G" --batch 32 --max-new-tokens 800 --no-cudnn-sdp \
      --out $O/gen_val600_{name}.jsonl 2>&1 | while IFS= read -r l; do echo "$(date +%s) $l"; done > $O/infer.log
  echo "[$A] rc ${PIPESTATUS[0]} $(date)"; wc -l $O/gen_val600_*.jsonl
  for f in $O/gen_val600_greedy.jsonl $O/gen_val600_dec.jsonl; do
    [ -s $f ] && $PY $W/code/tag_repair.py $f ${f%.jsonl}_r.jsonl
  done
done
gpu_log_end "m4 token_route two-step (forced list prefix, Y1 model): $ARMS val600 bs 32"
echo ALLDONE
