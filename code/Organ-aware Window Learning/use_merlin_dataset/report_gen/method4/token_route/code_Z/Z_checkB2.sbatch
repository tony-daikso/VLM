#!/bin/bash
#SBATCH -J m4tr_Zck
#SBATCH -A MST113181
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH -o /work/u3254574/Tony/VLM/OWL/report_gen/m4/token_route/logs/Z/slurm_%j.out
# Check B follow-up (+ shufimg_nocue = image-content control without cues). Check B: Z1 (runs/Z1/best, = the weights the main QA inference used) on held-out val QA (1,763) and trained val600 QA
# (1,799): shufall / noimg / nocue + 128-question reproduction of the main run per file. Same decode as Z_train.sbatch
# (infer_qa.py defaults: batch 32, greedy, max_new_tokens 48, --no-cudnn-sdp). Everything in the foreground
# (no bare wait: gpu_log_end kills / waits the logger PID only). Hard cap: python timeout 27 min.
# usage: sbatch -p dev -t 00:20:00 Z_checkB.sbatch
source /work/u3254574/Tony/VLM/OWL/report_gen/m4/token_route/sbatch/env.sh
CODE=$W/code_Z; cd $CODE
Q=$W/infer/qa/Z1
gpu_log_start
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
echo "[checkB] start $(date)"
timeout 13m $PY infer_qa_checkB.py --llm $MODEL --run $RUNS/Z1/best --root $DATA --no-cudnn-sdp --batch 32 \
  --shuffle-seed 20261126 --repro-n 0 --modes ${MODES:-noimg_nocue} \
  --job heldout=$W/data_Z/heldout_val_questions.jsonl:$Q/heldout_val:$Q/heldout_val_shuffle.jsonl \
  --job trained=$W/data_Z/qa_val600_trained.jsonl:$Q/trained_val600:$Q/trained_val600_shuffle.jsonl \
  > $Q/checkB${LOGSFX:-2}.log 2>&1
echo "[checkB] rc $? $(date)"; grep -E "^\[|donor" $Q/checkB${LOGSFX:-2}.log
wc -l $Q/*_${MODES:-noimg_nocue}.jsonl
gpu_log_end "m4 token_route Z check B: Z1 best QA ${MODES:-noimg_nocue} x heldout_val+trained_val600 follow-up ${MODES:-noimg_nocue}"
echo ALLDONE
