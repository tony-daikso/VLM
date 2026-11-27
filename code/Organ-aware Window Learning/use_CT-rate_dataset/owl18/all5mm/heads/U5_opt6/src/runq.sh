#!/bin/bash
# usage: runq.sh <queue.txt> <lanes> <out_dir> [ens]   (paths via env: PY, EMB, RADAR, SPLIT, LABELS, AUX)
# each queue line = opt6_u5.py head args; finished runs (meta.json present) are skipped by opt6_u5.py.
# `ens` as 4th arg: afterwards builds ens8_mt_age = mean of the 8 mt *_age runs (opt6 `avg`).
cd "$(dirname "$0")/.."
Q=$1; L=${2:-3}; OUTD=$3; ENS=$4
PY=${PY:-python}
mkdir -p "$OUTD" logs
COMMON="--split $SPLIT --labels $LABELS --aux $AUX --out_dir $OUTD"
[ -n "$EMB" ] && COMMON="$COMMON --emb_matrix $EMB"
[ -n "$OWLDIR" ] && COMMON="$COMMON --owl_emb_dir $OWLDIR"
[ -n "$RADAR" ] && COMMON="$COMMON --radar_h5 $RADAR"
export PY COMMON OUTD
tag=$(basename "$OUTD")
grep -v '^#' "$Q" | grep . | xargs -P "$L" -I{} bash -c 'n=$(echo "{}" | awk "{print \$2}"); /usr/bin/time -f "%e s wall" $PY src/opt6_u5.py $COMMON head {} > logs/'"$tag"'_$n.log 2>&1'
if [ "$ENS" = "ens" ]; then
  $PY src/opt6_u5.py $COMMON avg --name ens8_mt_age --runs mt6_age,mt6_age_s1,mt6_age_s2,mt6_age_s3,mt6_age_s4,mt11_age,mt11_age_s1,mt11_age_s2 > logs/${tag}_ens8_mt_age.log 2>&1
fi
echo "QUEUE_DONE $Q $OUTD $(date)" >> logs/queue.log
