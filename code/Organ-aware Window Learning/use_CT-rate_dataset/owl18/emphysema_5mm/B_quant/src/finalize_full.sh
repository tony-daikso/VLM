#!/bin/bash
# B_quant full-run finaliser (Spark).  Waits for work/DONE_spark (remote part2) and CT-rate work/DONE_ct (part1), pulls the CT-side
# features + histograms (rsync under owl18/hdd.lock), runs eq5_analyze.py on all 23,868 cases (tables/ = full run), pushes
# work/ + tables/ + src/ + logs/ back to CT-rate B_quant, then writes DONE_full on both hosts.  Resumable / idempotent.
cd $HOME/Desktop/Tony/emphysema_5mm/B_quant
CT=daikso@192.168.0.189; CB=/media/daikso/Tony/CT-rate/owl18/emphysema_5mm/B_quant; LK=/media/daikso/Tony/CT-rate/owl18/hdd.lock
PY=$HOME/Desktop/Tony/radar_env/bin/python
until [ -f work/DONE_spark ] && ssh -o BatchMode=yes $CT "test -f $CB/work/DONE_ct"; do sleep 300; done
echo "both extract parts done $(date)" >> logs/finalize.log
rsync -a --rsync-path="flock $LK rsync" $CT:$CB/work/feat_ct.jsonl work/feat_ct.jsonl
rsync -a --ignore-existing --rsync-path="flock $LK rsync" $CT:$CB/work/hist/ work/hist/
nice -n 10 $PY -B src/eq5_analyze.py > logs/analyze_full.log 2>&1 || { echo "analysis failed $(date)" >> logs/finalize.log; exit 1; }
rsync -a --ignore-existing --rsync-path="flock $LK rsync" work/hist/ $CT:$CB/work/hist/
rsync -a --rsync-path="flock $LK rsync" work/feat_spark.jsonl work/feat_spark_remote.jsonl work/features_5mm.csv.gz work/gbm_fusion_scores.csv.gz $CT:$CB/work/
rsync -a --rsync-path="flock $LK rsync" tables src logs $CT:$CB/
date > work/DONE_full; ssh -o BatchMode=yes $CT "date > $CB/work/DONE_full"
echo "finalised $(date)" >> logs/finalize.log
