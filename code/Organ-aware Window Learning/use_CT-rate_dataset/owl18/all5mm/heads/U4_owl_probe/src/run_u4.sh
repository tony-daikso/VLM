#!/bin/bash
# U4 OWL probe heads E0 / E2 / E3_late (std unit; mean + MIL max, then select-agg -> <exp>__sel__stdunit).
# usage: run_u4.sh <matrix.npz> <out_base> <NP> [modes...]
#   modes: v6     = original HP search (lr x wd x epoch grid, train 5-fold OOF) on v6 labels  -> <out_base>/v6
#          v61    = v6.1 labels, lr/wd/epochs fixed to the ORIGINAL v6 choice (= opt6/v6/retrain_v61.py) -> <out_base>/v61
#          v61own = v6.1 labels, lr/wd/epochs fixed to the choice of <out_base>/v6 (needs v6 first)  -> <out_base>/v61own
set -u
HERE=$(cd $(dirname $0) && pwd); BASE=$(dirname $HERE)
PY=${PY:-$HOME/Desktop/Tony/radar_env/bin/python}
MAT=$1; OUTB=$2; NP=$3; shift 3; MODES="${*:-v6 v61}"
cd $HERE
T0=$(date +%s)
jobs() {
  for m in $MODES; do for g in max mean; do for e in E3_late E2 E0; do echo "$m $e $g"; done; done; done
}
run_one() {   # mode exp agg
  m=$1; e=$2; g=$3
  case $m in
    v6)     L=$BASE/data_v6;  FX="" ;;
    v61)    L=$BASE/data_v61; FX="--fixed-hp-from $BASE/ref_v6_runs" ;;
    v61own) L=$BASE/data_v61; FX="--fixed-hp-from $OUTB/v6/runs" ;;
  esac
  mkdir -p $OUTB/$m/logs
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 $PY owl_probe.py probe --exp $e --agg $g --std unit --matrix $MAT --out-dir $OUTB/$m \
     --split $L/split.csv --labels $L/labels_disease18.csv $FX > $OUTB/$m/logs/probe_${e}_${g}_unit.log 2>&1 || echo "FAIL $m $e $g"
}
export -f run_one; export PY HERE BASE OUTB MAT
jobs | xargs -P $NP -L 1 bash -c 'run_one $0 $1 $2'
echo "probes done $(( $(date +%s) - T0 ))s"
for m in $MODES; do
  case $m in v6) L=$BASE/data_v6 ;; *) L=$BASE/data_v61 ;; esac
  $PY owl_probe.py select-agg --exp E0 E2 E3_late --std unit --matrix $MAT --out-dir $OUTB/$m \
     --split $L/split.csv --labels $L/labels_disease18.csv > $OUTB/$m/logs/select_agg_unit.log 2>&1 || echo "FAIL select-agg $m"
  $PY owl_probe.py verify --exp E0__mean__stdunit E3_late__max__stdunit --matrix $MAT --out-dir $OUTB/$m \
     --split $L/split.csv --labels $L/labels_disease18.csv > $OUTB/$m/logs/verify.log 2>&1 || echo "FAIL verify $m"
done
echo "ALL_DONE $OUTB $MODES $(( $(date +%s) - T0 ))s"
