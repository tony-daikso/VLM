#!/bin/bash
#SBATCH -J m4tr_Z
#SBATCH -A MST113181
#SBATCH --gres=gpu:1
#SBATCH -c 12
#SBATCH -o /work/u3254574/Tony/VLM/OWL/report_gen/m4/token_route/logs/Z/slurm_%j.out
# Z arms (multi-attribute QA): stage 2 from Y2's S1 (raw tokenizer) = Y2 stage-2 recipe (2 epochs, 2x8, no grad ckpt,
# --no-cudnn-sdp, aux 14/27 w 0.5, --aux-fx-other neg) + QA turns (data_Z/qa_train_<ARM>.jsonl, 3-6 per case,
# 50% QA-first), max-len 2816. Then: val600 report generation (greedy + DECODE.json ng8), held-out direct QA on full val
# (normal; Z1 also image-shuffled = Z1-shuffle), val600 trained-attribute QA (normal + shuffled).
# usage: sbatch -p normal -t 04:30:00 --export=ALL,ARM=Z1 Z_train.sbatch
#        bench: sbatch -p dev -t 00:30:00 --export=ALL,ARM=Z1,BENCH=1,QA=qa_raw_dev_Z1.jsonl Z_train.sbatch
source /work/u3254574/Tony/VLM/OWL/report_gen/m4/token_route/sbatch/env.sh
CODE=$W/code_Z; cd $CODE
: ${ARM:?ARM}
QA=$W/data_Z/${QA:-qa_train_${ARM}.jsonl}
[ -s $QA ] || { echo "missing $QA"; exit 1; }
STEPS=${STEPS:-"train infer qa"}
INIT=$RUNS/Y2/S1/final
R=$RUNS/${ARM}${BENCH:+_bench_$SLURM_JOB_ID}; mkdir -p $R $LOGS/Z
COMMON="--stage 2 --arm $ARM --llm $MODEL --root $DATA --init $INIT --aux-weight 0.5 --aux-layers 14,27 --aux-fx-other neg
  --tok-mode raw --max-len 2816 --micro-bs 2 --grad-accum 8 --num-workers 8 --no-cudnn-sdp --no-grad-ckpt --qa-train $QA"
gpu_log_start
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
echo "[cfg] ARM=$ARM QA=$QA STEPS=$STEPS BENCH=${BENCH:-0} out=$R"
if [ -n "$BENCH" ]; then
  $PY train_tr.py $COMMON --out $R --train-limit 64 --qa-min 6 --qa-max 6 --epochs 6 --max-steps 20 --val-n 8 --log-every 5 > $LOGS/Z/bench_${ARM}_${SLURM_JOB_ID}.log 2>&1
  echo "[bench] rc $?"; grep -E "step |peak|qa\]" $LOGS/Z/bench_${ARM}_${SLURM_JOB_ID}.log | tail -8
  gpu_log_end "m4 token_route Z bench: $ARM 20 steps 2x8 max-len 2816 (64 dev-extraction cases)"
  exit 0
fi
if [[ " $STEPS " == *" train "* ]]; then
  echo "[train] start $(date)"
  nice -n 10 $PY train_tr.py $COMMON --out $R --epochs 2 > $LOGS/Z/train_${ARM}_${SLURM_JOB_ID}.log 2>&1
  RC=$?; echo "[train] rc $RC $(date)"; tail -3 $LOGS/Z/train_${ARM}_${SLURM_JOB_ID}.log
  [ $RC = 0 ] || { gpu_log_end "m4 token_route Z: $ARM train FAILED"; exit 1; }
fi
O=$W/infer/val600/$ARM; mkdir -p $O
if [[ " $STEPS " == *" infer "* ]]; then
  GRID="greedy:1:0"
  DG=$($PY -c "import json,sys; d=json.load(open(sys.argv[1])); d=d.get('config', d); print(f\"dec:{float(d.get('repetition_penalty', 1.0))}:{int(d.get('no_repeat_ngram_size', 0))}\")" $W/DECODE.json) && GRID="$GRID,$DG"
  cp $W/DECODE.json $O/DECODE_used.json
  echo "[infer] grid $GRID start $(date)"
  $PY infer_tr.py --llm $MODEL --run $R/best --root $DATA --data $DATA/data/val600.jsonl --batch 32 --num-workers 4 \
     --no-cudnn-sdp --decode-grid "$GRID" --out $O/gen_val600_{name}.jsonl > $O/infer.log 2>&1
  echo "[infer] rc $? $(date)"; wc -l $O/gen_val600_*.jsonl
fi
if [[ " $STEPS " == *" qa "* ]]; then
  Q=$W/infer/qa/$ARM; mkdir -p $Q
  echo "[qa] start $(date)"
  $PY infer_qa.py --llm $MODEL --run $R/best --root $DATA --questions $W/data_Z/heldout_val_questions.jsonl \
     --out $Q/heldout_val.jsonl --batch 32 --no-cudnn-sdp > $Q/heldout.log 2>&1; echo "[qa] heldout rc $?"
  $PY infer_qa.py --llm $MODEL --run $R/best --root $DATA --questions $W/data_Z/qa_val600_trained.jsonl \
     --out $Q/trained_val600.jsonl --batch 32 --no-cudnn-sdp > $Q/trained.log 2>&1; echo "[qa] trained rc $?"
  if [ "$ARM" = Z1 ] || [ -n "$SHUF" ]; then
    $PY infer_qa.py --llm $MODEL --run $R/best --root $DATA --questions $W/data_Z/heldout_val_questions.jsonl \
       --out $Q/heldout_val_shuffle.jsonl --batch 32 --no-cudnn-sdp --shuffle-seed 20261126 > $Q/heldout_shuf.log 2>&1; echo "[qa] heldout shuffle rc $?"
    $PY infer_qa.py --llm $MODEL --run $R/best --root $DATA --questions $W/data_Z/qa_val600_trained.jsonl \
       --out $Q/trained_val600_shuffle.jsonl --batch 32 --no-cudnn-sdp --shuffle-seed 20261126 > $Q/trained_shuf.log 2>&1; echo "[qa] trained shuffle rc $?"
  fi
  wc -l $Q/*.jsonl
fi
gpu_log_end "m4 token_route Z: $ARM $STEPS (raw tok, Y2 S1 init, QA $(basename $QA), max-len 2816)"
echo ALLDONE
