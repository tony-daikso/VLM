#!/bin/bash
R=/home/daikso_spark/Desktop/Tony/holoct_thin
export HF_HOME=$R/cache/hf TMPDIR=$R/tmp HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=16 PYTHONWARNINGS=ignore
$R/env/bin/python -u $R/code/holoct_score.py --manifest $R/sanity5/manifest.csv --out_dir $R/sanity5/scores --repo $R/HoloCT --weights $R/weights/HoloCT-8B --mode kv --templates holo_binary,ask_yn --verify 3 --workers 4
echo RC=$?
