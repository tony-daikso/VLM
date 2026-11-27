#!/bin/bash
#SBATCH -J mx_inf_bench
#SBATCH -A MST113181
#SBATCH -p normal
#SBATCH --gres=gpu:1
#SBATCH -c 12
#SBATCH --mem=200G
#SBATCH -t 00:40:00
#SBATCH -o /work/u3254574/Tony/nod_xres/det_mixft/logs/slurm_%j.out
# det5mix 1-GPU benchmark: the SAME 200 train ids det_infer benchmarks with (every N/200-th line of train_ids.txt), thin then 5 mm.
# Outputs go to the same feats_<side>/<tag>/cases as the full run (resumable; the full run skips them).
# Submit only after train_mx has written checkpoint_final (and data_thin/READY exists for the thin part).
source /work/u3254574/Tony/nod_xres/det_mixft/src/env_infer.sh
NB=${NB:-200}
L=$D/lists/bench_ids.txt
N=$(wc -l < $IDS); ST=$(( N / NB ))
awk -v s=$ST 'NR % s == 1' $IDS | head -n $NB > $L
echo "det5mix checkpoint_final md5 $(md5sum $MX_TASK/fold_0/checkpoint_final.pth | cut -d' ' -f1)"
gpu_log_start
for SIDE in ${SIDES:-thin c5}; do
  set_side $SIDE || exit 2
  precheck $L $SIDE || { gpu_log_end "det5mix 推論 benchmark：precheck $SIDE 失敗" 0; exit 1; }
  t=$(date +%s); echo "$(date '+%F %T') start $SIDE ($TAG)"
  $PY $EXE --ids-file $L --tag $TAG --shard bench --workers ${WORKERS:-8} --post-workers ${POSTW:-3} > $D/logs/bench_${TAG}_${SLURM_JOB_ID}.log 2>&1 &
  PID=$!; wait $PID; echo "$(date '+%F %T') end $SIDE rc=$? $(( $(date +%s) - t ))s"
  $PY - $NE_OUT/$TAG/logs/log_${TAG}_bench.csv $N <<'PYEOF'
import sys, pandas as pd
d = pd.read_csv(sys.argv[1]); n = int(sys.argv[2])
print("BENCH per-case medians (s):", d[["load_s", "pp_s", "gpu_s", "cand_s", "post_s"]].median().round(2).to_dict(), "n", len(d))
f = pd.to_datetime(d.finished); w = (f.max() - f.min()).total_seconds() / max(len(d) - 1, 1)
print(f"BENCH steady-state wall s/case (1 GPU) = {w:.2f}; {n} cases = {n * w / 3600:.2f} GPU-h = {n * w / 3600 * 25:.0f} NT (H100 rate)")
PYEOF
done
gpu_log_end "det5mix 推論 1-GPU benchmark（${SIDES:-thin c5}，各 $NB 例）" $((2 * NB))
awk -F', ' 'NR>6 {s+=$3; n++} END {printf "BENCH util(after warm-up) mean %.1f%% over %d samples\n", s/n, n}' $D/logs/gpu_${SLURM_JOB_ID}.csv
echo ALLDONE
