#!/bin/bash
# dry run: stage 1 40 steps (640 train rows), stage 2 U-gt 30 steps from the dry-run adapter; GPU memory sampled
set -uo pipefail
TONY=/home/advantech/Desktop/Tony
B=$TONY/VLM/ctrate_report_gen_m4
PY=$TONY/tools/vllm-env/bin/python
export LD_LIBRARY_PATH=$TONY/tools/cuda-compat-13-4/usr/local/cuda-13.4/compat${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export PYTHONPATH=$TONY/tools/m4_pylib
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
D=$B/runs/dryrun; mkdir -p $D
cd $B/code
( while true; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits >> $D/gpu_mem.txt; sleep 5; done ) &
MON=$!
COMMON="--llm $TONY/models/Lingshu-7B --data $B/data/owlradar_owlstackcal --meta $B/features/owl_radar/token_meta.csv --in-dim 1792 --max-len 1280 --micro-bs 4 --grad-accum 4 --num-workers 2 --val-n 32 --log-every 5"
$PY train.py --stage 1 $COMMON --epochs 1 --train-limit 1600 --max-steps 40 --out $D/s1 > $D/s1.log 2>&1; echo "s1 rc $?" >> $D/rc.txt
$PY train.py --stage 2 $COMMON --epochs 1 --train-limit 1600 --max-steps 30 --init-adapter $D/s1/best/adapter.pt \
    --cue-source gt_dropout --cue-gt $B/cue/owlstackcal/cue_gt.json --cue-dropout 0.3 --cue-gt-map sample --out $D/s2 > $D/s2.log 2>&1; echo "s2 rc $?" >> $D/rc.txt
head -48 $B/data/owlradar_owlstackcal/val_dev600.jsonl > $D/val48.jsonl
$PY infer.py --llm $TONY/models/Lingshu-7B --run $D/s2/final --data $D/val48.jsonl --out $D/gen48.jsonl --batch 16 --max-new-tokens 640 > $D/infer.log 2>&1; echo "infer rc $?" >> $D/rc.txt
kill $MON
echo done >> $D/rc.txt
