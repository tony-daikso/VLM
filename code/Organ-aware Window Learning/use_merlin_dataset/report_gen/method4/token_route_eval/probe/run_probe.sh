#!/bin/bash
# Layer probe for a trained arm: unit-token hidden states (L0 8 14 20 27) -> side / level linear probes (same probe.py,
# labels, case subset, PCA 256 and sub protocol as probe_tokens/P_gt step (c), 11-23).
# usage: bash run_probe.sh <arm_tag> <run_dir> <prompts.jsonl> <builder.py> [extract_units.py args ...]
#   e.g. bash run_probe.sh X1 /path/runs/X1/best /path/data/prompts_all.jsonl code/probe/builders/token_route.py \
#            --code ~/Desktop/Tony/VLM/OWL/report_gen/m4/token_route/code --layout auto
# env: E (token_route_eval root), PY, LLM, CASES (default: <E>/probe/cases.npz, made once by make_cases.py),
#      LABELS (Spark probe_tokens/labels), OWL_SCORES (raw-OWL reference probe_scores.csv), SKIP_FWD=1, GPU_WAIT=1
# step 1 needs the GPU (waits until no compute process when GPU_WAIT=1); step 2 is CPU (nice 10).
set -euo pipefail
TAG=$1; RUN=$2; PROMPTS=$3; BUILDER=$4; shift 4
E=${E:-$HOME/Desktop/Tony/VLM/OWL/report_gen/m4/token_route_eval}
PY=${PY:-$HOME/Desktop/Tony/radar_env/bin/python}
export PYTHONPATH=${PYTHONPATH:-$HOME/Desktop/Tony/pylib2}
LABELS=${LABELS:-$HOME/Desktop/Tony/VLM/OWL/report_gen/m4/probe_tokens/labels}
OWL_SCORES=${OWL_SCORES:-$HOME/Desktop/Tony/VLM/OWL/report_gen/m4/probe_tokens/llm_U_gt/data/probe_scores.csv}
LLM=${LLM:-$HOME/Desktop/Tony/models/Lingshu-7B}
CASES=${CASES:-$E/probe/cases.npz}
O=$E/probe/$TAG; mkdir -p "$O/results"
log() { echo "[$(date '+%m-%d %H:%M:%S')] [probe $TAG] $*" | tee -a "$O/probe.log"; }
[ -s "$CASES" ] || { log "missing $CASES (run make_cases.py first)"; exit 1; }

if [ "${SKIP_FWD:-0}" != 1 ]; then
    if [ "${GPU_WAIT:-1}" = 1 ]; then
        while [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null)" ]; do sleep 60; done
    fi
    log "forward start"
    nice -n 10 "$PY" "$E/code/probe/extract_units.py" --builder "$BUILDER" --run "$RUN" --prompts "$PROMPTS" \
        --cases "$CASES" --llm "$LLM" --out "$O/hs" "$@" >> "$O/probe.log" 2>&1
    log "forward done"
fi
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
LAYERS=$("$PY" -c "import json,sys; print(' '.join(map(str, json.load(open(sys.argv[1]))['layers'])))" "$O/hs/info.json")
i=0
for LY in $LAYERS; do
    nice -n 10 "$PY" "$E/code/probe/probe.py" --cases "$CASES" --labels "$LABELS" --owl-scores "$OWL_SCORES" \
        --kid "$O/hs/kid.npy" --vert "$O/hs/vert.npy" --feat-ids "$O/hs/ids.npy" --layer $i --protocol sub --pca 256 \
        --tag "${TAG}_L$LY" --out "$O/results" >> "$O/probe.log" 2>&1
    log "layer $LY probed"; i=$((i + 1))
done
"$PY" "$E/code/probe/summarize.py" "$O/results" | tee "$O/summary.md"
log "done -> $O/summary.md"
