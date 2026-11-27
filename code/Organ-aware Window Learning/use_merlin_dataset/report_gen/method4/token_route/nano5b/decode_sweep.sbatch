#!/bin/bash
#SBATCH -J m4tr_dec
#SBATCH -A MST113181
#SBATCH -p dev
#SBATCH --gres=gpu:1
#SBATCH -c 12
#SBATCH -t 01:00:00
#SBATCH -o /work/u3254574/Tony/VLM/OWL/report_gen/m4/token_route/logs/slurm_%j.out
# Decoding sweep (11-24): repetition loops under greedy (cap 600: X1 26 / X2 31 / X3 64 of val600).
# Several arms on ONE H100, one process per arm running concurrently (HF eager decode at bs 32 is launch-bound, so
# two processes share the GPU well); each process loads the model once and runs every config of GRID in turn.
# bs 32 + same order as the greedy runs, so "text == greedy" measures only the decode change.
# Outputs: infer/val600_decode/<ARM>/gen_<name>.jsonl (+ infer_<job>.log); sweep table logs/decode_sweep_<job>.md
# usage: sbatch --export=ALL,ARMS="X2 X3",GRID="rp105ng8:1.05:8+ng8:1:8+rp105:1.05:0+rp110:1.1:0" decode_sweep.sbatch
#        (GRID entries joined by + : sbatch --export splits on commas)
#        (val600 only; test never read)
source /work/u3254574/Tony/VLM/OWL/report_gen/m4/token_route/sbatch/env.sh
cd $CODE
precheck || exit 1
[ -f $DATA/data/val600.jsonl ] && [ "$(wc -l < $DATA/data/val600.jsonl)" = 600 ] || { echo "val600.jsonl missing"; exit 1; }
gpu_log_start
ARMS=${ARMS:?ARMS}; GRID=${GRID:?GRID}; GRID=${GRID//+/,}; BS=${BS:-32}
export CUDA_VISIBLE_DEVICES=0
PIDS=""
for ARM in $ARMS; do
  O=$W/infer/val600_decode/$ARM; mkdir -p $O
  ( echo "[decode] $ARM start $(date) grid $GRID"
    $PY infer_tr.py --llm $MODEL --run $RUNS/$ARM/best --root $DATA --data $DATA/data/val600.jsonl --batch $BS \
       --num-workers 4 --no-cudnn-sdp --min-free-gb 10 --force-gpu --decode-grid "$GRID" --out $O/gen_{name}.jsonl 2>&1 \
       | grep -v Warning | while IFS= read -r l; do echo "$(date +%s) $l"; done
    echo "[decode] $ARM done $(date)" ) > $O/infer_${SLURM_JOB_ID}.log 2>&1 &
  PIDS="$PIDS $!"
done
for p in $PIDS; do wait $p; done
gpu_log_end "m4 token_route decode sweep [$ARMS] x [$GRID], val600 bs $BS, concurrent on 1 GPU"
# cheap metrics (no Qwen): loops / length / == greedy / regex side + vertebral level vs greedy and vs reference
GR=""; GN=""
for ARM in $ARMS; do
  GR="$GR $ARM=$W/infer/val600/$ARM/gen_val600.jsonl"
  for c in ${GRID//,/ }; do n=${c%%:*}; f=$W/infer/val600_decode/$ARM/gen_$n.jsonl
    [ "$(grep -c . $f 2>/dev/null)" = 600 ] && GN="$GN $ARM:$n=$f"; done
done
$PY $CODE/decode_sweep_metrics.py --data $DATA/data/val600.jsonl --greedy $GR --gen $GN \
   --out $LOGS/decode_sweep_${SLURM_JOB_ID}.json | tee $LOGS/decode_sweep_${SLURM_JOB_ID}.md
for ARM in $ARMS; do tail -3 $W/infer/val600_decode/$ARM/infer_${SLURM_JOB_ID}.log; done
echo ALLDONE
