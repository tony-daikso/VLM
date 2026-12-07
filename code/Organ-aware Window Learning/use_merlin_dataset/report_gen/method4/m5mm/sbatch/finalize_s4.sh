#!/bin/bash
# After every S4 shard passed (login node, light): manifest.csv, global validation of s4, unit layout check/regeneration, install overrides.
set -euo pipefail
source $(dirname "$0")/env5.sh
$PY $SRC5/pack_features5.py --root $M5 --mw-dir $CODE/mw_exp --manifest
$PY $SRC5/validate_stage.py --stage s4 --root $M5 --sample ${SAMPLE:-200}
$PY $SRC5/gen_unit_layout.py --meta $M5/feat5/token_meta.csv --out $M5/token_route
echo "next (single process): build_unit_labels.py -> build_jsonl.py -> build_tr_data.py (see README step 9)"
