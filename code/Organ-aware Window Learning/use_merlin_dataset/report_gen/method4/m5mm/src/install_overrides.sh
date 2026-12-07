#!/bin/bash
# Install the 5 mm overrides into the code copies on taipei1 (or any tree with code_*/ dirs):
#   tr_units.py    -> every <ROOT>/code_*/tr_units.py and <ROOT>/token_route/tr_units.py   (the 5 old copies are replaced by ONE file)
#   m4_common.py   -> every <ROOT>/code_*/m4lib/m4_common.py and <ROOT>/m4_common.py
# then md5-checks that all copies are identical to the m5mm canonical files.  Old files are kept as *.bak_thin (so a rerun is idempotent).
# usage: install_overrides.sh <ROOT with code_Y1 code_Y2 code_Z code_W token_route/ ...>   (default $M5_ROOT)
set -u
R=${1:-${M5_ROOT:-/mnt/home/tony.tu/Tony/merlin_m4}}
H=$(cd "$(dirname "$0")" && pwd)
md5f() { if command -v md5sum >/dev/null; then md5sum "$1" | cut -d' ' -f1; else md5 -q "$1"; fi; }
n=0; bad=0
inst() {  # src dst
  [ -e "$2" ] || return 0
  [ -e "$2.bak_thin" ] || cp -p "$2" "$2.bak_thin"
  cp "$1" "$2"; n=$((n+1))
  [ "$(md5f "$1")" = "$(md5f "$2")" ] || { echo "MD5 MISMATCH $2"; bad=$((bad+1)); }
}
for f in $R/code_*/tr_units.py $R/token_route/tr_units.py; do inst $H/tr_units.py $f; done
for f in $R/code_*/m4lib/m4_common.py $R/m4_common.py $R/token_route/m4lib/m4_common.py; do inst $H/m4lib/m4_common.py $f; done
echo "installed $n files, mismatches $bad"
for f in $R/code_*/tr_units.py $R/token_route/tr_units.py; do [ -e "$f" ] && echo "$(md5f $f)  $f"; done
grep -l "vert15\|rib15" $R/code_*/tr_units.py $R/code_*/m4lib/m4_common.py 2>/dev/null && { echo "WARNING: vert15/rib15 still present"; bad=$((bad+1)); }
[ $bad -eq 0 ]
