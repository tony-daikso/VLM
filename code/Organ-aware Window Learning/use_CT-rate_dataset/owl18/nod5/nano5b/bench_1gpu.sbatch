#!/bin/bash
#SBATCH -J n5_bench
#SBATCH -A MST113181
#SBATCH -p normal
#SBATCH --gres=gpu:1
#SBATCH -c 12
#SBATCH -t 00:40:00
#SBATCH -o /work/u3254574/Tony/nod5/logs/slurm_%j.out
# nod5 C group: 1-GPU benchmark, 200 cases of the nod5 extraction list (rest_clean + dev) on the C5 cache.
# DET = d913 (Dataset913, runnable once C5 is on nano5b) | det5v2 (B group's re-fine-tuned det5mm; needs DET5_TASK=<trainer folder>)
# Outputs go to the SAME feats/<tag>/cases as the full run (resumable; the full run skips these 200).
# usage: sbatch --export=ALL,DET=d913 bench_1gpu.sbatch
#        sbatch --export=ALL,DET=det5v2,DET5_TASK=/work/u3254574/Tony/<B 組路徑>/nnUNetTrainer_..._3d_fullres bench_1gpu.sbatch
source /work/u3254574/Tony/nod5/src/env.sh
case "$DET" in
  d913)   export NE_TASK=$D913_TASK; TAG=${TAG:-d913_c5} ;;
  det5v2) [ -f "$DET5_TASK/fold_0/checkpoint_final.pth" ] || { echo "DET5_TASK missing: $DET5_TASK"; exit 2; }
          export NE_TASK=$DET5_TASK N5_TRAINER_FALLBACK=nnUNetTrainerNoMirroring; TAG=${TAG:-det5v2_c5} ;;
  *) echo "DET must be d913 or det5v2"; exit 2 ;;
esac
NB=${NB:-200}
L=$D/lists/bench_${TAG}.txt
# ids whose C5 case has fully arrived (meta written last = completion marker), spread over the list (no size bias):
# lets the benchmark run when only part of C5 is on nano5b (A group: Spark half first)
while read i; do [ -f $NE_CACHE/meta/$i.json ] && echo $i; done < $D/lists/extract_ids_nod5.txt > $D/lists/present_${SLURM_JOB_ID}.txt
NP=$(wc -l < $D/lists/present_${SLURM_JOB_ID}.txt); ST=$(( NP / NB > 0 ? NP / NB : 1 ))
awk -v s=$ST 'NR % s == 1 || s == 1' $D/lists/present_${SLURM_JOB_ID}.txt | head -n $NB > $L
echo "bench: $NP of 17,804 ids present in C5; $(wc -l < $L) picked"
precheck_cache $L || exit 1
gpu_log_start
date
$PY $D/src/n5_extract.py --ids-file $L --tag $TAG --shard bench --workers ${WORKERS:-8} --post-workers ${POSTW:-3} \
  > $D/logs/bench_${TAG}_${SLURM_JOB_ID}.log 2>&1 &
PIDS="$!"
wait $PIDS     # only the worker (a bare wait would also wait for the nvidia-smi logger)
date
gpu_log_end "nod5 1-GPU benchmark $TAG（$NB 例）" $NB
# mean util after warm-up (skip the first 2 samples = model load) and per-stage seconds
awk -F', ' 'NR>2 {s+=$3; n++} END {printf "BENCH util(after warm-up) mean %.1f%% over %d samples\n", s/n, n}' $D/logs/gpu_${SLURM_JOB_ID}.csv
$PY - $NE_OUT/$TAG/logs/log_${TAG}_bench.csv <<'PYEOF'
import sys, pandas as pd
d = pd.read_csv(sys.argv[1])
print("BENCH per-case medians (s):", d[["load_s", "pp_s", "gpu_s", "cand_s", "post_s"]].median().round(2).to_dict(), "n", len(d))
f = pd.to_datetime(d.finished)
w = (f.max() - f.min()).total_seconds() / max(len(d) - 1, 1)
print(f"BENCH steady-state wall s/case (1 GPU) = {w:.2f} -> GPU-s/case = {w:.2f}; 17,804 cases = {17804 * w / 3600:.2f} GPU-h = {17804 * w / 3600 * 25:.0f} NT")
PYEOF
echo ALLDONE
