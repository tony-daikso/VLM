#!/bin/bash
# probe_tokens/P_gt steps (a)+(b) on CT-rate (nice, 3080 for the projector, CPU probes)
set -e
W=/media/daikso/Tony/VLM/OWL/report_gen/m4/probe_tokens/P_gt
BK=/media/daikso/Tony/A6000/Tony_backup_20261116/Tony/VLM/OWL
PY=/home/daikso/miniconda3/envs/radar/bin/python
L=/media/daikso/Tony/VLM/OWL/report_gen/m4/probe_tokens/labels
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
cd $W/code
date
[ -e $W/work/feat_b_vert.npy ] || nice -n 10 $PY extract_ab.py --store $BK/pillar_feats --adapter $BK/report_gen/m4/runs/P_gt/best/adapter.pt --labels $L --out $W/work
pr() { nice -n 10 $PY probe.py --cases $W/work/cases.npz --labels $L --owl-scores $BK/report_gen/m4/improve/probe/probe_scores.csv "$@" --out $W/results; }
for P in full sub; do
  pr --kid $W/work/feat_a_kid.npy --vert $W/work/feat_a_vert.npy --protocol $P --tag a_nopca --pca 0
  pr --kid $W/work/feat_a_kid.npy --vert $W/work/feat_a_vert.npy --protocol $P --tag a --pca 256
  pr --kid $W/work/feat_b_kid.npy --vert $W/work/feat_b_vert.npy --protocol $P --tag b --pca 256
done
date
echo ALLDONE
