#!/bin/bash
#SBATCH -J m4tr_Y1dry
#SBATCH -A MST113181
#SBATCH -p dev
#SBATCH --gres=gpu:1
#SBATCH -c 12
#SBATCH -t 00:25:00
#SBATCH -o /work/u3254574/Tony/VLM/OWL/report_gen/m4/token_route/logs/slurm_%j.out
# Arm Y1 dry run (1 H100, dev): 20 steps of the real Y1 config (code_Y1/train_Y1.sh args: X2 + --target-prefix unitlist,
# 4 x 4, --no-cudnn-sdp --no-grad-ckpt, log every step) into throw-away runs/bench_Y1_<job>/, then an 8-row val
# generation from it (pipeline check of the list split only). Reports s/step and peak memory. Test never read.
source /work/u3254574/Tony/VLM/OWL/report_gen/m4/token_route/sbatch/env.sh
CODE=$W/code_Y1; export PY
cd $CODE
precheck || exit 1
gpu_log_start
B=$RUNS/bench_Y1_$SLURM_JOB_ID; mkdir -p $B $LOGS/Y1
Y1_OUT=bench_Y1_$SLURM_JOB_ID/Y1 MICRO_BS=4 GRAD_ACCUM=4 bash train_Y1.sh $DATA $RUNS $MODEL --num-workers 8 \
  --no-cudnn-sdp --no-grad-ckpt --max-steps 20 --log-every 1 --val-n 16 > $LOGS/Y1/dry_${SLURM_JOB_ID}.log 2>&1 &
P=$!; wait $P; echo "dry train rc $?"
grep -E "^step|peak|\[model\]" $LOGS/Y1/dry_${SLURM_JOB_ID}.log | tail -24
$PY - $B/Y1/log.csv <<'PYEOF'
import csv, sys
r = [x for x in csv.DictReader(open(sys.argv[1])) if x["loss"]]
s = [float(x["sec_per_step"]) for x in r[3:]]
print(f"DRY s/step (steps 4-{len(r)}) mean {sum(s)/len(s):.2f}; peak {max(float(x['peak_gb']) for x in r):.1f} GB; "
      f"loss first {float(r[0]['loss']):.3f} last {float(r[-1]['loss']):.3f}")
PYEOF
$PY infer_tr.py --llm $MODEL --run $B/Y1/final --root $DATA --data $DATA/data/val600.jsonl --limit 8 --batch 8 \
  --max-new-tokens 96 --no-cudnn-sdp --out $B/gen_dry8.jsonl > $LOGS/Y1/dry_infer_${SLURM_JOB_ID}.log 2>&1 &
P=$!; wait $P; echo "dry infer rc $?"
head -c 1200 $B/gen_dry8.jsonl
gpu_log_end "m4 token_route Y1 dry run: 20 steps + 8-row generation check"
echo ALLDONE
