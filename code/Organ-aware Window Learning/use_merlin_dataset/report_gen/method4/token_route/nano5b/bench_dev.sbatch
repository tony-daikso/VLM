#!/bin/bash
#SBATCH -J m4tr_bench
#SBATCH -A MST113181
#SBATCH -p dev
#SBATCH --gres=gpu:1
#SBATCH -c 12
#SBATCH -t 00:50:00
#SBATCH -o /work/u3254574/Tony/VLM/OWL/report_gen/m4/token_route/logs/slurm_%j.out
# 1-H100 benchmark (throw-away weights in runs/bench_*): Stage 1 for S1_STEPS optimizer steps (gives the --init that
# stage 2 requires + S1 speed), then X2 (aux 0.5, layers 14/27, --aux-fx-other neg) for X2_STEPS steps at
# micro-bs 4 x accum 4 and micro-bs 8 x accum 2 (same effective batch 16). Step = optimizer step = 16 samples.
source /work/u3254574/Tony/VLM/OWL/report_gen/m4/token_route/sbatch/env.sh
cd $CODE
precheck || exit 1
gpu_log_start
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
S1N=${S1_STEPS:-20}; X2N=${X2_STEPS:-30}
B=$RUNS/bench_$SLURM_JOB_ID
COM="--llm $MODEL --root $DATA --max-len 1536 --val-n 16 --log-every 5 --num-workers 8"
mark() { echo "MARK $1 $(date +%s)" >> $LOGS/bench_marks_${SLURM_JOB_ID}.txt; }
mark S1_start
$PY train_tr.py --stage 1 --arm S1 $COM --out $B/S1 --max-steps $S1N --micro-bs 4 --grad-accum 4 > $LOGS/bench_S1_${SLURM_JOB_ID}.log 2>&1 &
P=$!; wait $P; echo "S1 rc $?"; mark S1_end
for cfg in 4x4 8x2; do
  M=${cfg%x*}; G=${cfg#*x}
  mark X2_${cfg}_start
  $PY train_tr.py --stage 2 --arm X2 $COM --init $B/S1/final --out $B/X2_$cfg --epochs 2 --max-steps $X2N \
      --micro-bs $M --grad-accum $G --aux-weight 0.5 --aux-layers 14,27 --aux-fx-other neg > $LOGS/bench_X2_${cfg}_${SLURM_JOB_ID}.log 2>&1 &
  P=$!; wait $P; echo "X2 $cfg rc $?"; mark X2_${cfg}_end
done
for f in $B/S1 $B/X2_4x4 $B/X2_8x2; do echo "== $f"; cat $f/log.csv 2>/dev/null; done
grep -h "^\[model\]\|^\[gpu\]\|Error\|error" $LOGS/bench_*_${SLURM_JOB_ID}.log | head -20
gpu_log_end "m4 token_route benchmark S1 x $S1N + X2 x $X2N (mbs 4x4, 8x2)"
echo ALLDONE
