#!/bin/bash
# Method-4 token-route arms (X1/X2/X3): standard val600 evaluation ON SPARK (Merlin report text stays on our machines).
# usage: bash eval_arm.sh <gen_val600.jsonl> <out_dir> [cue_log.jsonl]
#   out_dir basename = arm name (e.g. results/X1_val600); results: <out_dir>/{metrics.json, report.md,
#   per_case_categories.jsonl, attr_table.md, attr_per_case.jsonl}, log <out_dir>/eval.log
# Same recipe as every earlier arm (queue_cue/eval_one.sh, improve/eval_queue.sh):
#   evaluate.py = code_v2 copy (md5 64bc2767..., metrics identical to code_f 70d2c1a1...); disease14 prompt.md md5 01620827...,
#   run_disease14.py md5 51a44dc3...; Qwen3.8-27B-FP8 (Spark docker merlin-qwen-fp8, 127.0.0.1:8003, served name "qwen"),
#   temperature 0, thinking off, max_tokens 6000; val600 = m4/data_sub/val_qwen_subset_ids.txt; labels = val rows of
#   labels_disease14_all.jsonl (test rows not even copied); targets_v2/targets_val.jsonl; BERTScore roberta-large L17.
# env: EVAL_URL (default http://127.0.0.1:8003/v1), EVAL_JOBS (32; endpoint max-num-seqs 64),
#      NO_REQUEST=1 (score from cache only, never call Qwen), NO_BERT=1 (skip BERTScore), BERT_THREADS (8)
# Qwen down + uncached texts -> exits 3 and prints the start command (does NOT start Qwen itself).
# Test split is locked (evaluate.py refuses it; labels file holds val only). Everything runs under nice 19, CPU only.
set -uo pipefail
GEN=$(readlink -f "$1"); OUT=$(readlink -f "$2"); CUE=${3:-}
E=${E:-$HOME/Desktop/Tony/VLM/OWL/report_gen/m4/token_route_eval}
PY=${PY:-$HOME/Desktop/Tony/radar_env/bin/python}
export PYTHONPATH=${PYTHONPATH:-$HOME/Desktop/Tony/pylib2}      # transformers for BERTScore
URL=${EVAL_URL:-http://127.0.0.1:8003/v1}
JOBS=${EVAL_JOBS:-32}
CACHE=${EVAL_CACHE:-$E/eval/qwen_extract_cache_tr.jsonl}
BERT=${BERT_MODEL:-$HOME/Desktop/Tony/models/roberta-large}
NAME=$(basename "$OUT"); ROOT=$(dirname "$OUT")
mkdir -p "$OUT"; LOG=$OUT/eval.log
log() { echo "[$(date '+%m-%d %H:%M:%S')] [eval_arm $NAME] $*" | tee -a "$LOG" "$E/logs/STATUS.log"; }
START_CMD="ssh sparks 'docker start merlin-qwen-fp8'   # same container/config as before: Qwen3.8-27B-FP8, 127.0.0.1:8003, max-model-len 16384, gpu-mem 0.7, max-num-seqs 64; ready when curl -s 127.0.0.1:8003/v1/models answers (~5-10 min)"

COMMON=(--labels "$E/inputs/labels_val.jsonl" --meta "$E/inputs/metadata.csv" --disease14-dir "$E/disease14"
        --targets "$E/inputs/targets_val.jsonl" --ids "$E/inputs/val_qwen_subset_ids.txt" --split val)
ev() { CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=$((${BERT_THREADS:-8})) nice -n 19 "$PY" "$E/code/evaluate.py" --gen "$GEN" --name "$NAME" \
        "${COMMON[@]}" --url "$URL" --jobs "$JOBS" --cache "$CACHE" --out-root "$ROOT" "$@" < /dev/null >> "$LOG" 2>&1; }
nfail() { "$PY" -c "import json,sys; print(json.load(open(sys.argv[1]))['n_failed_or_unlabelled'])" "$OUT/extract_status.json" 2>/dev/null || echo NA; }
endpoint_ok() { "$PY" -c "import urllib.request,sys; urllib.request.urlopen(sys.argv[1] + '/models', timeout=10)" "$URL" 2>/dev/null; }

# ---- input checks: 600 rows, exactly the val600 ids
[ -s "$GEN" ] || { log "missing $GEN"; exit 1; }
"$PY" - "$GEN" "$E/inputs/val_qwen_subset_ids.txt" <<'EOF' || { log "generation file does not match val600 -> stop"; exit 1; }
import json, sys
ids = [json.loads(l).get("case_id") or json.loads(l).get("study_id") for l in open(sys.argv[1]) if l.strip()]
want = set(open(sys.argv[2]).read().split())
ok = len(ids) == 600 and set(ids) == want
print(f"rows {len(ids)}, unique {len(set(ids))}, in val600 {len(set(ids) & want)}/600")
sys.exit(0 if ok else 1)
EOF
log "start: gen $GEN ($(md5sum < "$GEN" | cut -c1-8)), jobs $JOBS, url $URL, NO_REQUEST=${NO_REQUEST:-0}"
T0=$(date +%s)

# ---- (1) Qwen back-extraction into the shared cache (up to 3 passes; later passes only retry failures)
if [ "${NO_REQUEST:-0}" != 1 ]; then
    for pass in 1 2 3; do
        if ! endpoint_ok; then
            ev --extract-only --no-request
            [ "$(nfail)" = 0 ] && { log "Qwen endpoint down, but all 600 texts are cached -> scoring"; break; }
            log "Qwen endpoint $URL is DOWN; uncached/failed texts: $(nfail). Start it with: $START_CMD"
            exit 3
        fi
        log "extract pass $pass"
        ev --extract-only
        log "extract pass $pass done, failed/unlabelled $(nfail)"
        [ "$(nfail)" = 0 ] && break
    done
fi

# ---- (2) scoring from the cache (all metrics; BERTScore on CPU)
BARGS=(--bertscore-model "$BERT" --bertscore-threads "${BERT_THREADS:-8}")
[ "${NO_BERT:-0}" = 1 ] && BARGS=()
CARGS=(); [ -n "$CUE" ] && CARGS=(--cue-log "$CUE")
log "scoring (no requests)"
ev --no-request "${BARGS[@]}" "${CARGS[@]}" || { log "evaluate.py scoring FAILED"; exit 1; }
nf=$("$PY" -c "import json,sys; print(json.load(open(sys.argv[1]))['qwen']['n_failed_or_unlabelled'])" "$OUT/metrics.json")
[ "$nf" = 0 ] || log "WARNING: $nf cases without a valid extraction (scored on the rest)"

# ---- (3) 21-attribute table + per-case attribute flags (asserted equal to metrics.json)
nice -n 19 "$PY" "$E/code/attr_table.py" --gen "$GEN" --out "$OUT" --title "$NAME" "${COMMON[@]:0:10}" \
    --cache "$CACHE" --metrics "$OUT/metrics.json" >> "$LOG" 2>&1 || { log "attr_table FAILED"; exit 1; }
log "done in $(( ($(date +%s) - T0) / 60 )) min -> $OUT/{metrics.json,report.md,attr_table.md}"
