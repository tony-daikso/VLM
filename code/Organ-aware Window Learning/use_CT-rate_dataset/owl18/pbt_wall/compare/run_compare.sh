#!/bin/bash
# pbt_wall/compare — one-command comparison table + gate verdict (CPU only, nice 10, OMP 2).
# usage:
#   run_compare.sh                    pilot3567: 3,567 common cases, routes.tsv + auto-discover, upper reference, train OOF only
#   run_compare.sh measure303         same, on the measure pilot cases (pbt_wall/pilot_cases.txt)
#   run_compare.sh final              pilot3567 + dev (FINAL decision only; dev = direction, verdict stays OOF)
#   run_compare.sh validate           validation runs (H·B self-check, train3 A/L0 variants, noise leakage check)
#   run_compare.sh <tag> <cases-file|all_train> [extra compare.py args]
# outputs: tables/<tag>/{summary.md,metrics.csv,delta_vs_HB.csv,pairwise.csv,coverage.csv,gates.json}, logs/<tag>.log
set -u
C=/media/daikso/Tony/CT-rate/owl18/pbt_wall/compare
PY=/home/daikso/miniconda3/envs/radar/bin/python
IDS=/media/daikso/Tony/CT-rate/owl18/airway_emb_pilot/lists/ids_pilot.txt
MP=/media/daikso/Tony/CT-rate/owl18/pbt_wall/pilot_cases.txt
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=
cd $C
mkdir -p logs tables
run() {  # tag, cases, args...
  local tag=$1 cases=$2; shift 2
  echo "== $tag ($cases) $*" | tee logs/$tag.log
  nice -n 10 $PY -W ignore src/compare.py --tag $tag --cases $cases "$@" >> logs/$tag.log 2>&1
  local rc=$?; echo "exit $rc" >> logs/$tag.log; echo "$tag exit $rc -> $C/tables/$tag/summary.md"
}
case "${1:-pilot3567}" in
  pilot3567) run pilot3567 $IDS --registry $C/routes.tsv --discover --upper ;;
  measure303) run measure303 $MP --registry $C/routes.tsv --discover --upper ;;
  final) run final_pilot3567 $IDS --registry $C/routes.tsv --discover --upper --final ;;
  validate)
    nice -n 10 $PY -W ignore src/make_validation_inputs.py > logs/make_validation_inputs.log 2>&1
    VR=$C/work/validation_inputs/routes_validation.tsv
    run val_pilot3567 $IDS --registry $VR --upper --no-gates
    run val_fulltrain all_train --registry $VR --upper --no-gates --nboot 300 ;;
  *) tag=$1; cases=$2; shift 2; run $tag $cases "$@" ;;
esac
