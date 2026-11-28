#!/bin/bash
#SBATCH -J owl_report
#SBATCH -A MST113181
#SBATCH -p dev
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH -t 00:15:00
# Live report stage on the GPU host: A+ prompt jsonl -> Lingshu-7B + T_unit_gt_pil LoRA (bf16, greedy) -> raw generation.
#   bash report.sh <in/report_prompt.jsonl> <out_dir>          (inside `sbatch --wrap`, or plain ssh on a GPU box)
#   sbatch [-t ..] report.sh <in.jsonl> <out_dir>              (the #SBATCH lines above are the defaults)
# Writes <out_dir>/report_raw.jsonl (infer.py rows: case_id, findings{disease: sentence}, raw), timing.json
# (load / generate seconds + Slurm submit/start for the queue wait), gpu_util.csv, DONE (exit code).
# Host settings come from env (defaults = nano5b): OWL_ROOT, OWL_PY, OWL_LLM, OWL_RUN, OWL_BATCH.
# GPU-cost policy: one short job per request, no idle reservation; nvidia-smi logger is killed explicitly (never a bare
# `wait`), job ends as soon as generation is written.
set -u
IN=${1:?prompt jsonl}; OUT=${2:?out dir}
ROOT=${OWL_ROOT:-/work/u3254574/Tony/owl_live}
PY=${OWL_PY:-/work/u3254574/Tony/envs/m4tr/bin/python}
LLM=${OWL_LLM:-/work/u3254574/Tony/models/Lingshu-7B}
RUN=${OWL_RUN:-$ROOT/models/T_unit_gt_pil}
BATCH=${OWL_BATCH:-8}
export HF_HOME=${HF_HOME:-/work/u3254574/Tony/hf_home} HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1
mkdir -p "$OUT"
T0=$(date +%s)
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv,noheader,nounits -l 5 > "$OUT/gpu_util.csv" 2>/dev/null &
LOGPID=$!
"$PY" "$ROOT/code/report/infer_live.py" --timing "$OUT/timing_infer.json" -- \
  --llm "$LLM" --run "$RUN" --data "$IN" --out "$OUT/report_raw.jsonl" --text-only \
  --batch "$BATCH" --max-new-tokens 512 --num-workers 0 --min-free-gb 20
RC=$?
kill $LOGPID 2>/dev/null; wait $LOGPID 2>/dev/null
EL=$(( $(date +%s) - T0 ))
SUB=""; START=""
if [ -n "${SLURM_JOB_ID:-}" ]; then
  SJ=$(scontrol show job "$SLURM_JOB_ID" 2>/dev/null)
  SUB=$(echo "$SJ" | grep -o 'SubmitTime=[^ ]*' | cut -d= -f2); START=$(echo "$SJ" | grep -o 'StartTime=[^ ]*' | cut -d= -f2)
fi
UTIL=$(awk -F', ' '{s+=$3; n++; if ($4>m) m=$4} END {if (n) printf "%.0f %d", s/n, m}' "$OUT/gpu_util.csv")
"$PY" - "$OUT" "$RC" "$EL" "${SLURM_JOB_ID:-}" "$SUB" "$START" "${SLURM_JOB_PARTITION:-}" "$UTIL" <<'EOF'
import datetime as dt, json, os, sys
out, rc, el, jid, sub, start, part = sys.argv[1:8]
util = (sys.argv[8].split() + ["", ""])[:2]
t = {}
p = os.path.join(out, "timing_infer.json")
if os.path.exists(p):
    t = json.load(open(p))
f = lambda s: dt.datetime.fromisoformat(s).timestamp() if s and s[0].isdigit() else None
q = (f(start) - f(sub)) if f(start) and f(sub) else None
t.update(rc=int(rc), job_wall_s=int(el), slurm_job_id=jid or None, partition=part or None, submit=sub or None,
         start=start or None, queue_wait_s=q, gpu_util_mean_pct=float(util[0]) if util[0] else None,
         gpu_mem_max_mib=int(util[1]) if util[1] else None, gpu_h=round(int(el) / 3600, 4),
         cost_ntd_est=round(int(el) / 3600 * 25, 2) if jid else None)
json.dump(t, open(os.path.join(out, "timing.json"), "w"), indent=1)
print("[report.sh]", json.dumps(t))
EOF
if [ -n "${SLURM_JOB_ID:-}" ]; then
  mkdir -p "$ROOT/logs"
  echo "| $SLURM_JOB_ID | $(date '+%F %T') | ${SLURM_JOB_PARTITION:-} | ${EL}s | util ${UTIL:-?} | rc $RC | $IN |" >> "$ROOT/logs/cost.md"
fi
echo "$RC" > "$OUT/DONE"
exit $RC
