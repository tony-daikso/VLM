#!/bin/bash
# Spark: pure 5 mm lobe features.  phase 1 = ids whose vol5 is on Spark (all5mm vol5 / vol5_redo / vol5_rerun), masks fetched
# per case from CT-rate all5mm/features/masks; phase 2 = CT-rate-side ids (reverse order), vol5 + mask fetched per case and
# deleted after use.  CT-rate runs the same list forward in parallel; duplicates are dropped at merge.
W=$HOME/Desktop/Tony/redo5mm/lobe5; A=$HOME/Desktop/Tony/all5mm; PY=$HOME/Desktop/Tony/radar_env/bin/python
CT=daikso@192.168.0.189; CA=/media/daikso/Tony/CT-rate/owl18/all5mm
cd $W
for ph in 1 2; do
  $PY src/lobe5_feats.py --ids-file work/ids_phase$ph.txt --out work/lobe5_spark.jsonl --mask-dir $W/fetch/none \
     --vol-dirs $A/vol5_rerun,$A/vol5_redo,$A/vol5 --a5-src $A/src --workers 14 \
     --remote $CT --remote-mask-dir $CA/features/masks --remote-vol-dir $CA/vol5 --fetch-dir $W/fetch > logs/lobe5_phase$ph.log 2>&1
done
echo LOBE5_SPARK_DONE >> logs/lobe5_phase2.log
