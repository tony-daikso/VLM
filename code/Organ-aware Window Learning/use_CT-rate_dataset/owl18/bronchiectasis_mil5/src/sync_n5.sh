#!/bin/bash
# usage: sync_n5.sh <ct|spark> <ids list name under work/> ...
# Streams missing per-case patch npy (size-checked) to nano5 cases/ via Spark's cm-nano5b2 socket, zstd-compressed.
# Retries with backoff until every id is present. Nothing is written on the Mac (pure pipe).
SRC=$1; shift
N5='ssh -o ControlMaster=no -o ControlPath=~/.ssh/cm-nano5b2 -o BatchMode=yes -o ServerAliveInterval=30 nano5b'
CTW=/media/daikso/Tony/CT-rate/owl18/bronchiectasis_mil5/work
SPW='~/Desktop/Tony/bronchiectasis_mil5/work'
NC=/work/u3254574/Tony/bronchiectasis_mil5/cases
TMP=$(mktemp -d)
for L in "$@"; do
  if [ $SRC = ct ]; then ssh CT-rate "cat $CTW/$L.txt"; else ssh sparks "cat $SPW/$L.txt"; fi
done | sort -u > $TMP/want.txt
back=30
for att in $(seq 1 30); do
  ssh sparks "$N5 'cd $NC && find . -name \"*.npy\" -size 5308544c | sed \"s#./##;s/.npy\$//\"'" | sort > $TMP/have.txt || { echo "$(date +%T) list failed, retry in $back s"; sleep $back; back=$((back*2>600?600:back*2)); continue; }
  comm -23 $TMP/want.txt $TMP/have.txt > $TMP/miss.txt
  n=$(wc -l < $TMP/miss.txt)
  echo "$(date +%T) $SRC attempt $att: want $(wc -l < $TMP/want.txt) missing $n"
  [ $n -eq 0 ] && { echo "SYNC_DONE $SRC"; rm -rf $TMP; exit 0; }
  if [ $SRC = ct ]; then
    sed 's/$/.npy/' $TMP/miss.txt | ssh CT-rate "cd $CTW/patches && tar cf - -T - | zstd -q -3 -T4" | ssh sparks "$N5 'cd $NC && zstd -q -d | tar xf -'"
  else
    sed 's/$/.npy/' $TMP/miss.txt | ssh sparks "cd $SPW/patches && tar cf - -T - | zstd -q -3 -T4 | $N5 'cd $NC && zstd -q -d | tar xf -'"
  fi
  rc=$?
  [ $rc -ne 0 ] && { echo "$(date +%T) stream rc=$rc, retry in $back s"; sleep $back; back=$((back*2>600?600:back*2)); } || back=30
done
echo "SYNC_GAVE_UP $SRC"; exit 1
