#!/bin/bash
# offload of the 16 mean-aggregation probe jobs (std unit + pooled) of the A6000 'full' run to the CT-rate RTX 3080
cd /media/daikso/Tony/CT-rate/owl18/owl_probe_3080/root/owl_probe
export OWL_ROOT=/media/daikso/Tony/CT-rate/owl18/owl_probe_3080/root OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
PY=~/miniconda3/envs/radar/bin/python
T0=$(date +%s)
{ for s in unit pooled; do for e in E3_late E2 E3 E0 E4 E1_lung E1_bone E1_mediastinal; do echo "$e $s"; done; done; } |
  xargs -P 3 -L 1 bash -c '$0 owl_probe.py probe --tag full --emb-dir /media/daikso/Tony/CT-rate/owl18/emb --exp $1 --agg mean --std $2 > full/logs/probe_$1_mean_$2.log 2>&1 || echo "FAIL $1 $2"' $PY
echo "RUN3080_DONE $(( $(date +%s) - T0 ))s"
