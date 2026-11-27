#!/bin/bash
#SBATCH -J m4tr_Mgen
#SBATCH -A MST113181
#SBATCH -p normal
#SBATCH --gres=gpu:1
#SBATCH -c 12
#SBATCH -t 00:30:00
#SBATCH -o /work/u3254574/Tony/VLM/OWL/report_gen/m4/token_route/logs/M/slurm_%j.out
# Two-step generation, mixed-list arms M1 / M2 (code_T/mix_list.py), step 2 on 1 H100: identical to T_gen.sbatch
# (Y1 runs/Y1/best, FORCED "Abnormal units:" prefix via code_T/infer_prefix.py, greedy + DECODE.json ng8, bs 32,
# max_new_tokens 800, --no-cudnn-sdp, tag_repair), except that the two arms run as two concurrent processes on the one
# GPU (same per-process batching as T; T_gen ran them one after the other at ~13 min per arm). Each process is wrapped
# in `timeout 26m` so gpu_log_end always writes the cost row and the job stays < 0.5 GPU-h (hard cap).
# Outputs infer/val600/<arm>/gen_val600_{greedy,dec}.jsonl (+ *_r.jsonl = tag_repair), infer.log. Val only.
source /work/u3254574/Tony/VLM/OWL/report_gen/m4/token_route/sbatch/env.sh
precheck || exit 1
ARMS=${ARMS:-"M1 M2"}
gpu_log_start
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
for A in $ARMS; do
  O=$W/infer/val600/$A; P=$O/prefix_${A}_val600.jsonl
  [ -s $P ] || { echo "missing $P"; continue; }
  cp $W/DECODE.json $O/DECODE_used.json
  echo "[$A] start $(date) prefix $P"
  ( timeout 26m $PY $W/code_T/infer_prefix.py --code $W/code_Y1 --llm $MODEL --run $RUNS/Y1/best --root $DATA \
      --data $DATA/data/val600.jsonl --prefix $P --decode-grid "greedy:1:0,dec:1.0:8" --batch 32 --max-new-tokens 800 \
      --no-cudnn-sdp --out $O/gen_val600_{name}.jsonl 2>&1 | while IFS= read -r l; do echo "$(date +%s) $l"; done > $O/infer.log
    echo "[$A] rc ${PIPESTATUS[0]} $(date)" ) &
  sleep 20
done
wait
for A in $ARMS; do
  O=$W/infer/val600/$A; wc -l $O/gen_val600_*.jsonl
  for f in $O/gen_val600_greedy.jsonl $O/gen_val600_dec.jsonl; do
    [ -s $f ] && [ $(wc -l < $f) = 600 ] && $PY $W/code/tag_repair.py $f ${f%.jsonl}_r.jsonl
  done
done
gpu_log_end "m4 token_route mixed list (forced list prefix, Y1 model): $ARMS val600 bs 32, 2 procs on 1 GPU"
echo ALLDONE
