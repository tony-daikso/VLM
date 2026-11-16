#!/bin/bash
# usage: run_owl.sh <tag> <n_parallel> [extra flags, e.g. --debug --quick]
# 1) one probe job per (experiment, aggregation), n_parallel processes on the GPU (the probes are CPU-launch bound)
# 2) select-agg, 3) OWL+RADAR stacks, 4) report.  Logs: <tag>/logs/
set -u
cd ~/Desktop/Tony/VLM/ctrate_owl18/owl_probe
PY=~/Desktop/Tony/VLM/ctrate_owl18/venv_xgb/bin/python
TAG=$1; NP=$2; shift 2; EXTRA="$*"
EXPS="E0 E1_lung E1_mediastinal E1_bone E2 E3 E3_late E4"
mkdir -p $TAG/logs
T0=$(date +%s)
$PY owl_probe.py probe --tag $TAG $EXTRA --cache-only > $TAG/logs/cache.log 2>&1 || { echo CACHE_FAIL; exit 1; }
# MIL (slow) jobs first
# std pooled = Merlin --standardize; std unit = per-unit z-score (RADAR style); MIL (slow) jobs first
{ for agg in max yaml; do for e in $EXPS; do echo "$e $agg pooled"; done; done
  for e in $EXPS; do echo "$e max unit"; done
  for e in $EXPS; do echo "$e mean unit"; echo "$e mean pooled"; done; } |
  xargs -P $NP -L 1 bash -c 'export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1; PY='$PY'; $PY owl_probe.py probe --tag '$TAG' '"$EXTRA"' --exp $0 --agg $1 --std $2 > '$TAG'/logs/probe_$0_$1_$2.log 2>&1 || echo "FAIL $0 $1 $2"'
echo "probes done $(( $(date +%s) - T0 ))s"
$PY owl_probe.py select-agg --tag $TAG $EXTRA > $TAG/logs/select_agg.log 2>&1 || echo FAIL select-agg
$PY owl_probe.py select-agg --tag $TAG $EXTRA --std unit > $TAG/logs/select_agg_unit.log 2>&1 || echo FAIL select-agg-unit
$PY owl_probe.py stack --tag $TAG $EXTRA --name stack_radar5_owlbest \
  --bases radar:lin_gate radar:mlp_gate radar:shared_mlp radar:organ_attn radar:xgb owl:best > $TAG/logs/stack_radar5_owlbest.log 2>&1 || echo FAIL stack1
$PY owl_probe.py stack --tag $TAG $EXTRA --name stack_radarlin_owlbest --bases radar:lin_gate owl:best > $TAG/logs/stack_radarlin_owlbest.log 2>&1 || echo FAIL stack2
$PY owl_probe.py report --tag $TAG $EXTRA > $TAG/logs/report.log 2>&1 || echo FAIL report
echo "ALL_DONE $TAG $(( $(date +%s) - T0 ))s"
