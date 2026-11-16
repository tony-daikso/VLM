#!/bin/bash
# CT-RATE method 4: full-dev (2,384) generation with the U-gt OWL+RADAR weights (runs/U_gt_owlradar/best), same jsonl /
# cue / settings as dev600. Waits until the T-gt dev600 generation is finished (state/T_gt_infer_dev600.ok) so it never
# shares the GPU with T-gt training. Then: copy to Spark out/m4/U_gt_owlradar/gen_dev_full.jsonl, backup to CT-rate,
# Spark evaluate_ctrate.py on U-gt itself (full dev -> out/eval/results_full_dev/m4_U_gt_owlradar_full_dev).
# Launch: setsid nohup bash code/run_U_gt_fulldev.sh > logs/pipeline_U_gt_fulldev.out 2>&1 < /dev/null &
set -uo pipefail
TONY=/home/advantech/Desktop/Tony
B=$TONY/VLM/ctrate_report_gen_m4
PY=$TONY/tools/vllm-env/bin/python
LLM=$TONY/models/Lingshu-7B
DATA=$B/data/owlradar_owlstackcal
CUE=$B/cue/owlstackcal/cue_gt.json
S2=$B/runs/U_gt_owlradar
GEN=$B/gen/U_gt_owlradar
SPARK=daikso_spark@192.168.0.95
SPARK_RG=Desktop/Tony/VLM/ctrate_report_gen
CTR=daikso@192.168.0.189
CTR_DIR=/media/daikso/Tony/CT-rate/report_gen_m4
NAME=m4_U_gt_owlradar_full_dev
export LD_LIBRARY_PATH=$TONY/tools/cuda-compat-13-4/usr/local/cuda-13.4/compat${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export PYTHONPATH=$TONY/tools/m4_pylib
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p $B/state $GEN
cd $B/code
log() { echo "[$(date '+%m-%d %H:%M:%S')] [U_gt_full] $*" | tee -a $B/logs/STATUS.log; }
ok() { [ -f $B/state/$1.ok ]; }

log "waiting for T-gt dev600 generation (state/T_gt_infer_dev600.ok)"
until ok T_gt_infer_dev600; do
    grep -qE "\[T_gt\] (train FAILED|inference FAILED)" $B/logs/STATUS.log && { log "T-gt failed -> starting anyway"; break; }
    sleep 60
done
sleep 30
if ! ok U_gt_infer_full; then
    log "full-dev inference start (2384)"
    $PY infer.py --llm $LLM --run $S2/best --data $DATA/val.jsonl --out $GEN/gen_dev_full.jsonl --batch 16 \
        --max-new-tokens 640 --cue-gt $CUE > $B/logs/infer_dev_full.log 2>&1 \
        && [ "$(wc -l < $GEN/gen_dev_full.jsonl)" = 2384 ] || { log "full-dev inference FAILED"; exit 1; }
    touch $B/state/U_gt_infer_full.ok; log "full-dev inference done ($(grep -c '"text": ""' $GEN/gen_dev_full.jsonl) empty)"
fi
rsync -a $B/gen/ $CTR:$CTR_DIR/gen/ && log "backup gen done" || log "backup FAILED (continuing)"
if ! ok U_gt_eval_full; then
    ssh -o BatchMode=yes $SPARK "mkdir -p $SPARK_RG/out/m4/U_gt_owlradar" \
        && scp -q $GEN/gen_dev_full.jsonl $GEN/gen_dev_full.cues.jsonl $SPARK:$SPARK_RG/out/m4/U_gt_owlradar/ \
        && log "copied to Spark out/m4/U_gt_owlradar/gen_dev_full.jsonl; eval start" \
        && ssh -o BatchMode=yes $SPARK "cd $SPARK_RG && python3 code/eval/evaluate_ctrate.py --gen out/m4/U_gt_owlradar/gen_dev_full.jsonl \
            --targets out/targets_dev.jsonl --labels src/full_v6_merged.jsonl --url http://127.0.0.1:8003/v1 \
            --cache out/eval/cache/qwen_extract_cache_v6.jsonl --jobs 32 \
            --out-root out/eval/results_full_dev --name $NAME > out/eval/logs/$NAME.log 2>&1" \
        && touch $B/state/U_gt_eval_full.ok && log "full-dev eval done" || { log "full-dev eval FAILED"; exit 1; }
fi
log "U-gt full-dev pipeline finished"
