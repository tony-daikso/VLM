#!/bin/bash
#SBATCH -J m4tr_y2B
#SBATCH -A MST113181
#SBATCH -p normal
#SBATCH --gres=gpu:1
#SBATCH -c 12
#SBATCH -t 05:15:00
#SBATCH -o /work/u3254574/Tony/VLM/OWL/report_gen/m4/token_route/logs/slurm_%j.out
# Arm Y2 phase B (1 H100; 11-25 raw variant: est 3.6 GPU-h, -t 1.5x; stage 2 = 2x8 no-ckpt per bench 498810, S1 = 4x4 no-ckpt as phase A): code_Y2/train_Y2.sh = own full stage 1 (956 steps)
# -> stage 2 = X2 recipe (2 epochs, batch 4x4, aux 14/27 w 0.5, --aux-fx-other neg, --no-cudnn-sdp) with the phase-A
# tokenizer variant (VARG) -> val600 generation from runs/Y2/Y2/best (greedy + the DECODE.json config when present,
# one model load) -> layer-probe forward (last-token + mean readouts, layers 0 8 14 20 27).
# usage: sbatch --export=ALL,VARG="--q-cap 6 --mean-skip --max-len 1792"[,STEPS="train infer probe"] y2_phaseB.sbatch
source /work/u3254574/Tony/VLM/OWL/report_gen/m4/token_route/sbatch/env.sh
CODE=$W/code_Y2
cd $CODE
precheck || exit 1
[ -f $DATA/data/val600.jsonl ] && [ "$(wc -l < $DATA/data/val600.jsonl)" = 600 ] || { echo "val600.jsonl missing"; exit 1; }
: ${VARG:?VARG}
export VARG
STEPS=${STEPS:-"train infer probe"}
R=$RUNS/Y2; mkdir -p $R
gpu_log_start
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
echo "[cfg] VARG=$VARG STEPS=$STEPS"
if [[ " $STEPS " == *" train "* ]]; then
  echo "[train] start $(date)"
  PY=$PY MICRO_BS=${MICRO_BS:-2} GRAD_ACCUM=${GRAD_ACCUM:-8} S1_MICRO_BS=${S1_MICRO_BS:-4} S1_GRAD_ACCUM=${S1_GRAD_ACCUM:-4} bash $CODE/train_Y2.sh $DATA $R $MODEL --num-workers 8 --no-cudnn-sdp --no-grad-ckpt > $LOGS/Y2_train_${SLURM_JOB_ID}.log 2>&1 &
  P=$!; wait $P; RC=$?; echo "[train] rc $RC $(date)"; tail -3 $LOGS/Y2_train_${SLURM_JOB_ID}.log
  [ $RC = 0 ] || { gpu_log_end "m4 token_route Y2 phase B: train FAILED"; exit 1; }
fi
O=$W/infer/val600/Y2; mkdir -p $O
if [[ " $STEPS " == *" infer "* ]]; then
  GRID="greedy:1:0"
  if [ -f $W/DECODE.json ]; then
    DG=$($PY -c "import json,sys; d=json.load(open(sys.argv[1])); d=d.get('config', d); print(f\"dec:{float(d.get('repetition_penalty', 1.0))}:{int(d.get('no_repeat_ngram_size', 0))}\")" $W/DECODE.json) && GRID="$GRID,$DG"
    cp $W/DECODE.json $O/DECODE_used.json
  fi
  echo "[infer] grid $GRID start $(date)"
  $PY infer_tr.py --llm $MODEL --run $R/Y2/best --root $DATA --data $DATA/data/val600.jsonl --batch 32 \
     --num-workers 4 --no-cudnn-sdp --decode-grid "$GRID" --out $O/gen_val600_{name}.jsonl 2>&1 \
     | while IFS= read -r l; do echo "$(date +%s) $l"; done > $O/infer.log &
  P=$!; wait $P; echo "[infer] rc $? $(date)"; wc -l $O/gen_val600_*.jsonl
fi
if [[ " $STEPS " == *" probe "* ]]; then
  PR=$W/probe; mkdir -p $PR/hs
  echo "[probe] start $(date)"
  $PY $CODE/probe_y2/extract_units_mean.py --builder $PR/code/probe/builders/token_route.py --run $R/Y2/best \
     --prompts $DATA/data/prompts_trval.jsonl --cases $PR/probe/cases.npz --llm $MODEL --out $PR/hs/Y2 \
     --code $CODE --layout auto --batch 16 --opt root=$DATA --opt no_cudnn_sdp=1 > $PR/hs/Y2_extract.log 2>&1 &
  P=$!; wait $P; echo "[probe] rc $? $(date)"; tail -3 $PR/hs/Y2_extract.log
fi
gpu_log_end "m4 token_route Y2 phase B: $STEPS ($VARG)"
echo ALLDONE
