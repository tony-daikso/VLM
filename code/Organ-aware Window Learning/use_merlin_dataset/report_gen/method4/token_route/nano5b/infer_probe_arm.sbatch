#!/bin/bash
#SBATCH -J m4tr_inf
#SBATCH -A MST113181
#SBATCH -p normal
#SBATCH --gres=gpu:1
#SBATCH -c 12
#SBATCH -t 00:30:00
#SBATCH -o /work/u3254574/Tony/VLM/OWL/report_gen/m4/token_route/logs/slurm_%j.out
# One arm on 1 H100: (1) val600 generation from runs/<ARM>/best (+ aux-head logits for X2/X3), --no-cudnn-sdp;
# (2) layer-probe forward (extract_units.py, prompt-only, probe subset 5,490 train/val cases, layers 0 8 14 20 27).
# Outputs: infer/val600/<ARM>/{gen_val600.jsonl, aux_val600.npz, infer.log}; probe/hs/<ARM>/{kid,vert,present,ids}.npy.
# usage: sbatch --export=ALL,ARM=X1[,BS=32][,STEPS="infer probe"] infer_probe_arm.sbatch     (val only; test never read)
source /work/u3254574/Tony/VLM/OWL/report_gen/m4/token_route/sbatch/env.sh
cd $CODE
precheck || exit 1
[ -f $DATA/data/val600.jsonl ] && [ "$(wc -l < $DATA/data/val600.jsonl)" = 600 ] || { echo "val600.jsonl missing"; exit 1; }
gpu_log_start
ARM=${ARM:?ARM}; BS=${BS:-32}; STEPS=${STEPS:-"infer probe"}
O=$W/infer/val600/$ARM; mkdir -p $O
if [[ " $STEPS " == *" infer "* ]]; then
  AUX=""; [ -f $RUNS/$ARM/best/aux_heads.pt ] && AUX="--aux-out $O/aux_val600.npz"
  echo "[infer] $ARM start $(date)"
  $PY infer_tr.py --llm $MODEL --run $RUNS/$ARM/best --root $DATA --data $DATA/data/val600.jsonl --batch $BS \
     --num-workers 4 --no-cudnn-sdp --out $O/gen_val600.jsonl $AUX 2>&1 | while IFS= read -r l; do echo "$(date +%s) $l"; done > $O/infer.log &
  P=$!; wait $P; echo "[infer] $ARM rc $? $(date)"; grep -c . $O/gen_val600.jsonl
fi
if [[ " $STEPS " == *" probe "* ]]; then
  PR=$W/probe; mkdir -p $PR/hs
  echo "[probe] $ARM start $(date)"
  $PY $PR/code/probe/extract_units.py --builder $PR/code/probe/builders/token_route.py --run $RUNS/$ARM/best \
     --prompts $DATA/data/prompts_trval.jsonl --cases $PR/probe/cases.npz --llm $MODEL --out $PR/hs/$ARM \
     --code $CODE --layout auto --batch 16 --opt root=$DATA --opt no_cudnn_sdp=1 > $PR/hs/${ARM}_extract.log 2>&1 &
  P=$!; wait $P; echo "[probe] $ARM rc $? $(date)"; tail -3 $PR/hs/${ARM}_extract.log
fi
gpu_log_end "m4 token_route $ARM: $STEPS (val600 bs $BS / probe fwd)"
echo ALLDONE
