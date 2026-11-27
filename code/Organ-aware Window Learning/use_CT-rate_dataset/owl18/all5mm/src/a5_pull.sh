#!/bin/bash
# all5mm: pull finished nano5 outputs (RADAR npz, OWL emb, TS masks) to CT-rate features/ through the Mac (nothing stored on
# the Mac).  Only files not yet on CT-rate are sent; one nano5 session at a time (ControlMaster MaxSessions).
set -euo pipefail
N=/work/james128333/Tony/all5mm/out
C=/media/daikso/Tony/CT-rate/owl18/all5mm/features
S=$(mktemp -d)
SUBS="radar owl/emb/baseline owl/emb/lung_L-600_W1500 owl/emb/mediastinal_L40_W400 owl/emb/bone_L400_W1800"; [ "${A5_PULL_MASKS:-0}" = 1 ] && SUBS="$SUBS masks"
for sub in $SUBS; do
  ssh nano5 "cd $N/$sub && find . -maxdepth 1 -type f ! -name '.*' ! -name '*.tmp.*' -printf '%f\n' | sort" > $S/n.lst
  ssh CT-rate "mkdir -p $C/$sub && cd $C/$sub && find . -maxdepth 1 -type f ! -name '.*' ! -name '*.tmp.*' -printf '%f\n' | sort" > $S/c.lst
  comm -23 $S/n.lst $S/c.lst > $S/todo.lst
  n=$(wc -l < $S/todo.lst | tr -d ' ')
  if [ "$n" -gt 0 ]; then
    split -l 2000 $S/todo.lst $S/part_
    for p in $S/part_*; do
      ssh nano5 "cd $N/$sub && tar cf - -T -" < $p | ssh CT-rate "cd $C/$sub && tar xf -"
      rm -f $p
    done
  fi
  echo "$(date '+%F %T') $sub +$n (nano5 $(wc -l < $S/n.lst))"
done
rm -rf $S
