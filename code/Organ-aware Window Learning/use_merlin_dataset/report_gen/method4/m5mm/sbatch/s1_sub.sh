#!/bin/bash
# S1 worker for one id list ($1 = ids file, $2 = tag): S1a worker5 (TS --fast + prep + patches from vol5) -> S1b organ3 (5 windows) ->
# S1c bone3 + rib3 (3 windows each).  Sequential inside one process chain, so K chains can share one GPU (S1_K in s1.sbatch).
# prep / masks / patches are KEPT (S2a and S3 read them).
set -uo pipefail
source $(dirname "$0")/env5.sh
IDS=$1; TAG=$2
cd $CODE/mw_exp
rc=0
$PY $SRC5/worker5.py --config $CFG --vol5 $M5/vol5 --out $M5/ts5 --ids-file $IDS --split-csv $LISTS/split_trval.csv --tag $TAG || rc=1
# extract*.py take the done-marker (patches/<id>.json) + prep from owl5/{prep,patches} = symlinks to ts5
$PY $M5_MWSRC/extract.py --config $CFG --all-prep --ids-file $IDS || rc=1
$PY $M5_MWSRC/extract_bones.py --config $CFG --organ-map organ_map_bones.yaml --emb-subdir emb_bones --ids-file $IDS || rc=1
$PY $M5_MWSRC/extract_bones.py --config $CFG --organ-map organ_map_ribs.yaml --emb-subdir emb_ribs --ids-file $IDS || rc=1
echo "S1_SUB_DONE $TAG rc=$rc"
exit $rc
