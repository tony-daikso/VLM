#!/bin/bash
#SBATCH -J m4tr_Y1inf
#SBATCH -A MST113181
#SBATCH -p normal
#SBATCH --gres=gpu:1
#SBATCH -c 12
#SBATCH -t 00:45:00
#SBATCH -o /work/u3254574/Tony/VLM/OWL/report_gen/m4/token_route/logs/slurm_%j.out
# Arm Y1 on 1 H100 (same recipe as infer_probe_arm.sbatch, code_Y1): (1) val600 greedy generation from runs/Y1/best
# (+ aux logits), max_new_tokens 800 (list line + report); (2) val600 generation with token_route/DECODE.json if it
# exists; (3) layer-probe forward (extract_units.py, prompt-only, probe subset, layers 0 8 14 20 27).
# Outputs infer/val600/Y1/{gen_val600.jsonl (greedy), gen_val600_decode.jsonl, aux_val600.npz, *.log}; probe/hs/Y1/.
# usage: sbatch [--export=ALL,STEPS="greedy decode probe",BS=32] Y1_infer_probe.sbatch     (val only; test never read)
source /work/u3254574/Tony/VLM/OWL/report_gen/m4/token_route/sbatch/env.sh
CODE=$W/code_Y1
cd $CODE
precheck || exit 1
[ -f $DATA/data/val600.jsonl ] && [ "$(wc -l < $DATA/data/val600.jsonl)" = 600 ] || { echo "val600.jsonl missing"; exit 1; }
gpu_log_start
ARM=Y1; BS=${BS:-32}; STEPS=${STEPS:-"greedy decode probe"}; RUN=$RUNS/Y1/best
O=$W/infer/val600/$ARM; mkdir -p $O
if [[ " $STEPS " == *" greedy "* ]]; then
  echo "[greedy] start $(date)"
  $PY infer_tr.py --llm $MODEL --run $RUN --root $DATA --data $DATA/data/val600.jsonl --batch $BS --max-new-tokens 800 \
     --num-workers 4 --no-cudnn-sdp --out $O/gen_val600.jsonl --aux-out $O/aux_val600.npz > $O/infer_greedy.log 2>&1 &
  P=$!; wait $P; echo "[greedy] rc $? $(date)"; grep -c . $O/gen_val600.jsonl
fi
if [[ " $STEPS " == *" decode "* ]]; then
  if [ -f $W/DECODE.json ]; then
    cp $W/DECODE.json $O/DECODE_used.json
    echo "[decode] start $(date) $(cat $W/DECODE.json | tr -d '\n' | cut -c1-300)"
    $PY infer_tr.py --llm $MODEL --run $RUN --root $DATA --data $DATA/data/val600.jsonl --batch $BS --max-new-tokens 800 \
       --num-workers 4 --no-cudnn-sdp --decode-json $W/DECODE.json --out $O/gen_val600_decode.jsonl > $O/infer_decode.log 2>&1 &
    P=$!; wait $P; echo "[decode] rc $? $(date)"; grep -c . $O/gen_val600_decode.jsonl
  else
    echo "[decode] $W/DECODE.json missing -> greedy only"
  fi
fi
if [[ " $STEPS " == *" probe "* ]]; then
  PR=$W/probe; mkdir -p $PR/hs
  echo "[probe] start $(date)"
  $PY $PR/code/probe/extract_units.py --builder $PR/code/probe/builders/token_route.py --run $RUN \
     --prompts $DATA/data/prompts_trval.jsonl --cases $PR/probe/cases.npz --llm $MODEL --out $PR/hs/$ARM \
     --code $CODE --layout auto --batch 16 --opt root=$DATA --opt no_cudnn_sdp=1 > $PR/hs/${ARM}_extract.log 2>&1 &
  P=$!; wait $P; echo "[probe] rc $? $(date)"; tail -3 $PR/hs/${ARM}_extract.log
fi
gpu_log_end "m4 token_route Y1: $STEPS (val600 bs $BS / probe fwd)"
echo ALLDONE
