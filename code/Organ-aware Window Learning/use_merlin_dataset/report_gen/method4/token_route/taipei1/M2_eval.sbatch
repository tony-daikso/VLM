#!/bin/bash
#SBATCH -J m4tr_M2ev
#SBATCH -p p01
#SBATCH -x cnode2-001
#SBATCH --gres=gpu:h100:1
#SBATCH -c 12
#SBATCH -o /mnt/home/tony.tu/Tony/merlin_m4/logs/M/slurm_%j.out
# M2 val600 generation on 1 GPU (val only). M2 = Y1's own greedy list with all fracture pairs replaced by the T2 list's (code_T/mix_list.py).
#   A. Y1 greedy val600 (infer/val600/Y1/gen_val600.jsonl) unless it exists
#   B. mix_list.py (CPU) -> infer/val600/M2/prefix_M2_val600.jsonl  (needs infer/val600/T2/prefix_T2_val600.jsonl + logs/T/list_T2_val600.json
#      copied from nano5b; M1 prefix is produced too; ignore it)
#   C. forced-prefix generation with runs/Y1/best (infer_prefix.py), greedy + DECODE.json ng8, bs 32, max_new_tokens 800, then tag_repair
# Outputs infer/val600/M2/gen_val600_{greedy,dec}.jsonl (+ *_r.jsonl). The Qwen scoring (token_route_eval/eval_arm.sh) is not run here.
# usage: sbatch M2_eval.sbatch
mkdir -p /mnt/home/tony.tu/Tony/merlin_m4/logs/M
source /mnt/home/tony.tu/Tony/merlin_m4/sbatch/env.sh
require_1gpu || exit 1
precheck $W/code_T/infer_prefix.py $W/code_T/mix_list.py $W/code_Y1/infer_tr.py $RUNS/Y1/best $W/DECODE.json $W/data/val600.jsonl || exit 1
A=M2; O=$W/infer/val600/$A; Y1O=$W/infer/val600/Y1; mkdir -p $O $Y1O $LOGS/M
gpu_log_start
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
if [ ! -s $Y1O/gen_val600.jsonl ]; then
  echo "[A] Y1 greedy start $(date)"
  ( cd $W/code_Y1 && $PY infer_tr.py --llm $MODEL --run $RUNS/Y1/best --root $DATA --data $DATA/data/val600.jsonl --batch 32 \
      --max-new-tokens 800 --num-workers 4 --no-cudnn-sdp --out $Y1O/gen_val600.jsonl --aux-out $Y1O/aux_val600.npz ) > $Y1O/infer_greedy.log 2>&1
  echo "[A] rc $? $(date)"
fi
P=$O/prefix_${A}_val600.jsonl
if [ ! -s $P ]; then
  for f in $W/infer/val600/T2/prefix_T2_val600.jsonl $W/logs/T/list_T2_val600.json $Y1O/gen_val600.jsonl; do
    [ -s $f ] || { echo "missing $f"; gpu_log_end "m4 M2 eval: missing input"; exit 1; }
  done
  mkdir -p $LOGS/M
  $PY $W/code_T/mix_list.py --root $W --out-dir infer/val600 --md logs/M/list_M_val600.md --json logs/M/list_M_val600.json > $LOGS/M/mix_list_${SLURM_JOB_ID}.log 2>&1
  echo "[B] mix_list rc $?"
fi
[ -s $P ] || { echo "missing $P"; gpu_log_end "m4 M2 eval: no prefix"; exit 1; }
cp $W/DECODE.json $O/DECODE_used.json
echo "[C] start $(date) prefix $P"
$PY $W/code_T/infer_prefix.py --code $W/code_Y1 --llm $MODEL --run $RUNS/Y1/best --root $DATA \
    --data $DATA/data/val600.jsonl --prefix $P --decode-grid "greedy:1:0,dec:1.0:8" --batch 32 --max-new-tokens 800 \
    --no-cudnn-sdp --out $O/gen_val600_{name}.jsonl 2>&1 | while IFS= read -r l; do echo "$(date +%s) $l"; done > $O/infer.log
echo "[C] rc ${PIPESTATUS[0]} $(date)"
wc -l $O/gen_val600_*.jsonl
for f in $O/gen_val600_greedy.jsonl $O/gen_val600_dec.jsonl; do
  [ -s $f ] && [ $(wc -l < $f) = 600 ] && $PY $W/code_W/tag_repair.py $f ${f%.jsonl}_r.jsonl
done
gpu_log_end "m4 token_route M2 (forced list prefix, Y1 model) val600 bs 32"
echo ALLDONE
