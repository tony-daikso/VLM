#!/bin/bash
# CT-RATE method 4, first arm U-gt with OWL (16 units x 1792, per-unit z-score) + RADAR (whole + 26 organs x 256)
# image tokens (pack_owl_radar.py, multi-source ImageAdapter). A6000 only.
#   1) Stage 1: adapter only (LLM frozen), 1 epoch                       -> runs/owlradar_s1
#   2) Stage 2 U-gt: LoRA r16 + adapter, 2 epochs, cue gt_dropout 0.3 map sample (Merlin U_gt recipe)
#                                                                        -> runs/U_gt_owlradar
#   3) dev600 generation from runs/U_gt_owlradar/best                    -> gen/U_gt_owlradar/dev600.jsonl
#   4) copy weights + logs + generation to CT-rate (backup)
#   5) generation -> Spark, evaluate_ctrate.py (Qwen v6 re-extraction, shared cache) -> results m4_U_gt_owlradar_dev600
# Each step writes state/<step>.ok; a rerun skips finished steps. test_locked is never packed / read.
# Launch: setsid nohup bash code/run_U_gt_owlradar.sh > logs/pipeline.out 2>&1 < /dev/null &
set -uo pipefail
TONY=/home/advantech/Desktop/Tony
B=$TONY/VLM/ctrate_report_gen_m4
PY=$TONY/tools/vllm-env/bin/python
LLM=$TONY/models/Lingshu-7B
DATA=$B/data/owlradar_owlstackcal
META=$B/features/owl_radar/token_meta.csv
CUE=$B/cue/owlstackcal/cue_gt.json
S1=$B/runs/owlradar_s1
S2=$B/runs/U_gt_owlradar
GEN=$B/gen/U_gt_owlradar
SPARK=daikso_spark@192.168.0.95
SPARK_RG=Desktop/Tony/VLM/ctrate_report_gen
CTR=daikso@192.168.0.189
CTR_DIR=/media/daikso/Tony/CT-rate/report_gen_m4
NAME=m4_U_gt_owlradar_dev600
export LD_LIBRARY_PATH=$TONY/tools/cuda-compat-13-4/usr/local/cuda-13.4/compat${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export PYTHONPATH=$TONY/tools/m4_pylib
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p $B/state $B/logs $GEN
cd $B/code
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a $B/logs/STATUS.log; }
ok() { [ -f $B/state/$1.ok ]; }
COMMON="--llm $LLM --data $DATA --meta $META --in-dim 1792 --max-len 1280 --micro-bs 4 --grad-accum 4 --num-workers 2"

if ! ok stage1; then
    log "stage 1 start"
    $PY train.py --stage 1 $COMMON --epochs 1 --out $S1 --log-every 20 > $B/logs/stage1.log 2>&1 \
        && [ -f $S1/best/adapter.pt ] || { log "stage 1 FAILED"; exit 1; }
    touch $B/state/stage1.ok; log "stage 1 done"
fi
if ! ok stage2; then
    log "stage 2 (U-gt) start"
    $PY train.py --stage 2 $COMMON --epochs 2 --init-adapter $S1/best/adapter.pt --cue-source gt_dropout \
        --cue-gt $CUE --cue-dropout 0.3 --cue-gt-map sample --out $S2 --log-every 20 > $B/logs/stage2_U_gt.log 2>&1 \
        && [ -d $S2/best/lora ] || { log "stage 2 FAILED"; exit 1; }
    touch $B/state/stage2.ok; log "stage 2 done"
fi
if ! ok infer_dev600; then
    log "dev600 inference start"
    $PY infer.py --llm $LLM --run $S2/best --data $DATA/val_dev600.jsonl --out $GEN/dev600.jsonl --batch 16 \
        --max-new-tokens 640 --cue-gt $CUE > $B/logs/infer_dev600.log 2>&1 \
        && [ "$(wc -l < $GEN/dev600.jsonl)" = 600 ] || { log "inference FAILED"; exit 1; }
    touch $B/state/infer_dev600.ok; log "dev600 inference done ($(grep -c '"text": ""' $GEN/dev600.jsonl) empty texts)"
fi
if ! ok backup; then
    log "backup -> CT-rate:$CTR_DIR"
    ssh -o BatchMode=yes $CTR "mkdir -p $CTR_DIR/runs $CTR_DIR/gen $CTR_DIR/features_meta $CTR_DIR/cue" \
        && rsync -a $S1 $S2 $CTR:$CTR_DIR/runs/ && rsync -a $B/gen/ $CTR:$CTR_DIR/gen/ \
        && rsync -a $B/logs $CTR:$CTR_DIR/ && rsync -a $B/cue/ $CTR:$CTR_DIR/cue/ \
        && rsync -a $B/features/owl_radar/token_meta.csv $B/features/owl_radar/owl_zstats.npz \
               $B/features/owl_radar/pack_meta.json $CTR:$CTR_DIR/features_meta/ \
        && rsync -a $B/code $CTR:$CTR_DIR/ \
        && touch $B/state/backup.ok && log "backup done" || log "backup FAILED (continuing)"
fi
if ! ok eval_dev600; then
    log "eval on Spark start"
    ssh -o BatchMode=yes $SPARK "mkdir -p $SPARK_RG/out/m4/U_gt_owlradar" \
        && scp -q $GEN/dev600.jsonl $SPARK:$SPARK_RG/out/m4/U_gt_owlradar/gen_dev600.jsonl \
        && ssh -o BatchMode=yes $SPARK "cd $SPARK_RG && python3 code/eval/evaluate_ctrate.py --gen out/m4/U_gt_owlradar/gen_dev600.jsonl \
            --targets out/targets_dev.jsonl --labels src/full_v6_merged.jsonl --url http://127.0.0.1:8003/v1 \
            --cache out/eval/cache/qwen_extract_cache_v6.jsonl --jobs 32 --ids out/dev600_ids.txt \
            --out-root out/eval/results --name $NAME > out/eval/logs/$NAME.log 2>&1" \
        && touch $B/state/eval_dev600.ok && log "eval done" || { log "eval FAILED"; exit 1; }
fi
log "pipeline finished"
