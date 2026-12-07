#!/bin/bash
# Global (whole-stage) acceptance on the login node: bash validate_global.sh s0|s1a|s1b|s1c|s2a|s2b|s3|s4 [extra validate_stage args]
# Counts over all 20,364 ids + deep checks on a random sample.  s3: run merge_measure.py first.
set -uo pipefail
source $(dirname "$0")/env5.sh
st=$1; shift
$PY $SRC5/validate_stage.py --stage $st --root $M5 "$@"
