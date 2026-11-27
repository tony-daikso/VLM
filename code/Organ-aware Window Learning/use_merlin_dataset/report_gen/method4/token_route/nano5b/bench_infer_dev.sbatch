#!/bin/bash
#SBATCH -J m4tr_binf
#SBATCH -A MST113181
#SBATCH -p dev
#SBATCH --gres=gpu:1
#SBATCH -c 12
#SBATCH -t 00:20:00
#SBATCH -o /work/u3254574/Tony/VLM/OWL/report_gen/m4/token_route/logs/slurm_%j.out
# Inference benchmark (1 H100): X2/best on the first 96 val600 rows, batch 32, --no-cudnn-sdp, aux logits on.
# Throw-away outputs in infer/bench_<job>/. nvidia-smi every 1 s -> logs/gpu_<job>.csv; cost -> logs/cost.md.
source /work/u3254574/Tony/VLM/OWL/report_gen/m4/token_route/sbatch/env.sh
cd $CODE
precheck || exit 1
T_JOB0=$(date +%s)
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv,noheader,nounits -l 1 > $LOGS/gpu_${SLURM_JOB_ID}.csv &
GPULOG_PID=$!
B=$W/infer/bench_$SLURM_JOB_ID; mkdir -p $B
BS=${BS:-32}; LIM=${LIM:-96}
$PY infer_tr.py --llm $MODEL --run $RUNS/X2/best --root $DATA --data $DATA/data/val600.jsonl --limit $LIM --batch $BS \
   --num-workers 4 --no-cudnn-sdp --out $B/gen.jsonl --aux-out $B/aux.npz 2>&1 | while IFS= read -r l; do echo "$(date +%s) $l"; done > $B/infer.log &
P=$!; wait $P; echo "infer rc $?"
gpu_log_end "m4 token_route infer benchmark X2 val600 first $LIM rows, bs $BS"
cat $B/infer.log | grep -v Warning | tail -20
python3 - $B/gen.jsonl <<'PYEOF'
import json, sys
r = [json.loads(l) for l in open(sys.argv[1])]
n = [x["n_new_tokens"] for x in r]
print(f"rows {len(r)}, new tokens mean {sum(n)/len(n):.0f} max {max(n)}, hit 600: {sum(x >= 600 for x in n)}")
PYEOF
awk -F', ' '$4>20000 {s+=$3; n++} END {printf "util while model loaded (mem>20GB): mean %.0f%% over %d s\n", s/n, n}' $LOGS/gpu_${SLURM_JOB_ID}.csv
echo ALLDONE
