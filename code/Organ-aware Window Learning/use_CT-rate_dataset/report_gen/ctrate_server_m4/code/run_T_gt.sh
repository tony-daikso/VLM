#!/bin/bash
# CT-RATE method 4, control arm T-gt: text only (no image tokens, no adapter, no stage 1), same jsonl / cue as U-gt
# (OWL+RADAR stack_radar5_owl3 Platt scores, t_f1 thresholds_owlstackcal.csv; gt_dropout 0.3 map sample), LoRA 2 epochs.
# Waits until the U-gt dev600 generation is finished (state/infer_dev600.ok: the GPU cannot hold U-gt inference and a
# second training at once), then: train -> dev600 generation -> backup to CT-rate -> Spark evaluate_ctrate.py.
# Launch: setsid nohup bash code/run_T_gt.sh > logs/pipeline_T_gt.out 2>&1 < /dev/null &
set -uo pipefail
TONY=/home/advantech/Desktop/Tony
B=$TONY/VLM/ctrate_report_gen_m4
PY=$TONY/tools/vllm-env/bin/python
LLM=$TONY/models/Lingshu-7B
DATA=$B/data/owlradar_owlstackcal
CUE=$B/cue/owlstackcal/cue_gt.json
RUN=$B/runs/T_gt
GEN=$B/gen/T_gt
SPARK=daikso_spark@192.168.0.95
SPARK_RG=Desktop/Tony/VLM/ctrate_report_gen
CTR=daikso@192.168.0.189
CTR_DIR=/media/daikso/Tony/CT-rate/report_gen_m4
NAME=m4_T_gt_dev600
export LD_LIBRARY_PATH=$TONY/tools/cuda-compat-13-4/usr/local/cuda-13.4/compat${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export PYTHONPATH=$TONY/tools/m4_pylib
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p $B/state $B/logs $GEN
cd $B/code
log() { echo "[$(date '+%m-%d %H:%M:%S')] [T_gt] $*" | tee -a $B/logs/STATUS.log; }
ok() { [ -f $B/state/$1.ok ]; }

log "waiting for U-gt dev600 generation (state/infer_dev600.ok)"
until ok infer_dev600; do
    grep -qE "stage 2 FAILED|inference FAILED|stage 1 FAILED" $B/logs/STATUS.log && { log "U-gt pipeline failed -> starting T-gt anyway"; break; }
    sleep 60
done
sleep 30                                                    # let the inference process release the GPU
if ! ok T_gt_train; then
    log "train start (text-only, LoRA 2 epochs, gt_dropout 0.3)"
    $PY train.py --stage 2 --text-only --llm $LLM --data $DATA --max-len 1280 --micro-bs 4 --grad-accum 4 \
        --num-workers 2 --epochs 2 --cue-source gt_dropout --cue-gt $CUE --cue-dropout 0.3 --cue-gt-map sample \
        --out $RUN --log-every 20 > $B/logs/T_gt_train.log 2>&1 \
        && [ -d $RUN/best/lora ] || { log "train FAILED"; exit 1; }
    touch $B/state/T_gt_train.ok; log "train done"
fi
if ! ok T_gt_infer_dev600; then
    log "dev600 inference start"
    $PY infer.py --text-only --llm $LLM --run $RUN/best --data $DATA/val_dev600.jsonl --out $GEN/dev600.jsonl \
        --batch 16 --max-new-tokens 640 --cue-gt $CUE > $B/logs/T_gt_infer_dev600.log 2>&1 \
        && [ "$(wc -l < $GEN/dev600.jsonl)" = 600 ] || { log "inference FAILED"; exit 1; }
    touch $B/state/T_gt_infer_dev600.ok; log "dev600 inference done"
fi
if ! ok T_gt_backup; then
    ssh -o BatchMode=yes $CTR "mkdir -p $CTR_DIR/runs $CTR_DIR/gen" \
        && rsync -a $RUN $CTR:$CTR_DIR/runs/ && rsync -a $B/gen/ $CTR:$CTR_DIR/gen/ && rsync -a $B/logs $CTR:$CTR_DIR/ \
        && rsync -a $B/code $CTR:$CTR_DIR/ \
        && touch $B/state/T_gt_backup.ok && log "backup done" || log "backup FAILED (continuing)"
fi
if ! ok T_gt_eval_dev600; then
    log "eval on Spark start"
    ssh -o BatchMode=yes $SPARK "mkdir -p $SPARK_RG/out/m4/T_gt" \
        && scp -q $GEN/dev600.jsonl $SPARK:$SPARK_RG/out/m4/T_gt/gen_dev600.jsonl \
        && ssh -o BatchMode=yes $SPARK "cd $SPARK_RG && python3 code/eval/evaluate_ctrate.py --gen out/m4/T_gt/gen_dev600.jsonl \
            --targets out/targets_dev.jsonl --labels src/full_v6_merged.jsonl --url http://127.0.0.1:8003/v1 \
            --cache out/eval/cache/qwen_extract_cache_v6.jsonl --jobs 32 --ids out/dev600_ids.txt \
            --out-root out/eval/results --name $NAME > out/eval/logs/$NAME.log 2>&1" \
        && touch $B/state/T_gt_eval_dev600.ok && log "eval done" || { log "eval FAILED"; exit 1; }
fi
log "T-gt pipeline finished"
