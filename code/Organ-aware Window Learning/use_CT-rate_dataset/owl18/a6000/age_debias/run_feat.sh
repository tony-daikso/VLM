#!/bin/bash
# F-level queue: 12 configs x {max, mean}, 3 parallel GPU processes (each < 2.5 GB)
cd ~/Desktop/Tony/VLM/ctrate_owl18/age_debias
PY=../venv_xgb/bin/python
T0=$(date +%s)
{ for agg in max mean; do
  echo "--method base --agg $agg"
  echo "--method add --g mlp --frozen 0 --agg $agg"
  echo "--method add --g spline --frozen 0 --agg $agg"
  echo "--method add --g mlp --frozen 1 --agg $agg"
  echo "--method add --g spline --frozen 1 --agg $agg"
  echo "--method rubi --g mlp --agg $agg"
  echo "--method rubi --g spline --agg $agg"
  for l in 0.1 0.3 1 3; do echo "--method grl --lam $l --agg $agg"; done
  echo "--method resid --agg $agg"
done; } | xargs -P 3 -L 1 bash -c 'export OMP_NUM_THREADS=2; ../venv_xgb/bin/python ad_feat.py "$@" > "logs/feat_$(echo "$@" | tr -d " -" ).log" 2>&1 || echo "FAIL $@"' _
echo "FEAT_ALL_DONE $(( $(date +%s) - T0 ))s"
