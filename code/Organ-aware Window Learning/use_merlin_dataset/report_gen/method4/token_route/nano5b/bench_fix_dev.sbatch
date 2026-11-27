#!/bin/bash
#SBATCH -J m4tr_bfix
#SBATCH -A MST113181
#SBATCH -p dev
#SBATCH --gres=gpu:1
#SBATCH -c 12
#SBATCH -t 00:25:00
#SBATCH -o /work/u3254574/Tony/VLM/OWL/report_gen/m4/token_route/logs/slurm_%j.out
# Fix check (1 H100): X2 30 steps, micro-bs 4 x accum 4 (the code default), same seed / data / lr schedule:
#   orig = train_tr.py as built (cuDNN SDPA, grad ckpt on)   fix = --no-cudnn-sdp --no-grad-ckpt
# per-step loss compared (log-every 1); then S1 20 steps with the fix (speed) and the worst-case memory batch
# (4 longest train rows, no ckpt). Throw-away weights in runs/bench_<job>/. nvidia-smi every 1 s.
source /work/u3254574/Tony/VLM/OWL/report_gen/m4/token_route/sbatch/env.sh
cd $CODE
precheck || exit 1
T_JOB0=$(date +%s)
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv,noheader,nounits -l 1 > $LOGS/gpu_${SLURM_JOB_ID}.csv &
GPULOG_PID=$!
B=$RUNS/bench_$SLURM_JOB_ID
M=$LOGS/bench_marks_${SLURM_JOB_ID}.txt
COM="--llm $MODEL --root $DATA --max-len 1536 --val-n 16 --log-every 1 --num-workers 8 --micro-bs 4 --grad-accum 4"
X2="--stage 2 --arm X2 --init $RUNS/bench_495951/S1/final --epochs 2 --max-steps 30 --aux-weight 0.5 --aux-layers 14,27 --aux-fx-other neg"
FIX="--no-cudnn-sdp --no-grad-ckpt"
for v in orig fix; do
  E=""; [ $v = fix ] && E="$FIX"
  echo "$v start $(date +%s)" >> $M
  $PY train_tr.py $COM $X2 $E --out $B/X2_$v > $LOGS/bench_X2_${v}_${SLURM_JOB_ID}.log 2>&1 &
  P=$!; wait $P; echo "X2 $v rc $?"; echo "$v end $(date +%s)" >> $M
done
echo "S1fix start $(date +%s)" >> $M
$PY train_tr.py $COM --stage 1 --arm S1 --max-steps 20 $FIX --out $B/S1_fix > $LOGS/bench_S1_fix_${SLURM_JOB_ID}.log 2>&1 &
P=$!; wait $P; echo "S1 fix rc $?"; echo "S1fix end $(date +%s)" >> $M
$PY $W/sbatch/prof_tr.py --code $CODE --root $DATA --llm $MODEL --init $RUNS/bench_495951/S1/final --skip-dl \
   --micro-bs 4 --steps 3 --configs 4_off_nocudnn_longest > $LOGS/bench_longest_${SLURM_JOB_ID}.log 2>&1 &
P=$!; wait $P; echo "longest rc $?"
gpu_log_end "m4 token_route fix check: X2 orig vs fix 30 steps, S1 fix 20, longest batch"
python3 - $B $LOGS/gpu_${SLURM_JOB_ID}.csv $M <<'PYEOF'
import csv, sys, datetime as dt
B, G, M = sys.argv[1:]
def rows(p):
    return [r for r in csv.DictReader(open(p)) if r["loss"]]
o, f = rows(f"{B}/X2_orig/log.csv"), rows(f"{B}/X2_fix/log.csv")
print("step  loss_orig  loss_fix  diff")
for a, b in zip(o[:12], f[:12]):
    print(f"{a['step']:>4} {float(a['loss']):.5f} {float(b['loss']):.5f} {float(b['loss']) - float(a['loss']):+.5f}")
d = [abs(float(a['loss']) - float(b['loss'])) for a, b in zip(o[:10], f[:10])]
print(f"steps 1-10 max |diff| {max(d):.5f} mean {sum(d)/len(d):.5f}")
for name, rr in (("orig", o), ("fix", f), ("S1fix", rows(f"{B}/S1_fix/log.csv"))):
    s = [float(r["sec_per_step"]) for r in rr[3:]]
    print(f"{name}: s/step (steps 4+) mean {sum(s)/len(s):.2f}, peak {max(float(r['peak_gb']) for r in rr):.1f} GB")
# training-period util: samples while the GPU holds > 20 GB, between a run's first and last logged step
marks = {l.split()[0] + "_" + l.split()[1]: int(l.split()[2]) for l in open(M)}
g = []
for l in open(G):
    t, i, u, m = [x.strip() for x in l.split(",")]
    g.append((dt.datetime.strptime(t, "%Y/%m/%d %H:%M:%S.%f").timestamp(), int(u), int(m)))
for v in ("orig", "fix", "S1fix"):
    s = [u for t, u, m in g if marks[v + "_start"] <= t <= marks[v + "_end"] and m > 20000]
    print(f"{v}: GPU util while training (mem>20GB) mean {sum(s)/max(len(s),1):.0f}% over {len(s)} s")
PYEOF
grep -h "longest\|OOM\|\[4_off" $LOGS/bench_longest_${SLURM_JOB_ID}.log
echo ALLDONE
