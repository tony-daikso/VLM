#!/bin/bash
#SBATCH -J xres_bench
#SBATCH -A MST113181
#SBATCH -p normal
#SBATCH --gres=gpu:1
#SBATCH -c 12
#SBATCH --mem=200G
#SBATCH -t 00:50:00
#SBATCH -o /work/u3254574/Tony/nod_xres/det_infer/logs/slurm_%j.out
# nod_xres B group: 1-GPU benchmark of the THIN-input extraction, 200 train cases (spread over the list), d913 then det5v2.
# Outputs go to the same feats_thin/<tag>/cases as the full run (resumable; the full run skips these 200).
# usage: sbatch /work/u3254574/Tony/nod_xres/det_infer/src/bench_1gpu.sbatch
source /work/u3254574/Tony/nod_xres/det_infer/src/env.sh
NB=${NB:-200}
L=$D/lists/bench_ids.txt
N=$(wc -l < $D/lists/train_ids.txt); ST=$(( N / NB ))
awk -v s=$ST 'NR % s == 1' $D/lists/train_ids.txt | head -n $NB > $L
precheck_thin $L || exit 1
gpu_log_start
for DET in d913 det5v2; do
  set_det $DET || exit 2
  t=$(date +%s); echo "$(date '+%F %T') start $DET ($TAG)"
  $PY $D/src/xres_extract.py --ids-file $L --tag $TAG --shard bench --workers ${WORKERS:-8} --post-workers ${POSTW:-3} \
    > $D/logs/bench_${TAG}_${SLURM_JOB_ID}.log 2>&1 &
  PID=$!; wait $PID; echo "$(date '+%F %T') end $DET rc=$? $(( $(date +%s) - t ))s"
  $PY - $NE_OUT/$TAG/logs/log_${TAG}_bench.csv $N <<'PYEOF'
import sys, pandas as pd
d = pd.read_csv(sys.argv[1]); n = int(sys.argv[2])
print("BENCH per-case medians (s):", d[["load_s", "pp_s", "gpu_s", "cand_s", "post_s"]].median().round(2).to_dict(), "n", len(d))
f = pd.to_datetime(d.finished); w = (f.max() - f.min()).total_seconds() / max(len(d) - 1, 1)
print(f"BENCH steady-state wall s/case (1 GPU) = {w:.2f}; {n} cases = {n * w / 3600:.2f} GPU-h = {n * w / 3600 * 25:.0f} NT (H100 rate)")
PYEOF
done
gpu_log_end "nod_xres 薄切 1-GPU benchmark d913+det5v2（各 $NB 例）" $((2 * NB))
awk -F', ' 'NR>6 {s+=$3; n++} END {printf "BENCH util(after warm-up) mean %.1f%% over %d samples\n", s/n, n}' $D/logs/gpu_${SLURM_JOB_ID}.csv
echo ALLDONE
