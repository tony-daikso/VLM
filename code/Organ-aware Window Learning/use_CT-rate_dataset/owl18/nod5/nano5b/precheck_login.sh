#!/bin/bash
# nod5: light file check on the login node before sbatch (no compute): every id of the list has C5/MC5/meta with already_5mm
# usage: bash /work/u3254574/Tony/nod5/src/precheck_login.sh [ids file, default lists/extract_ids_nod5.txt]
source /work/u3254574/Tony/nod5/src/env.sh
precheck_cache ${1:-$D/lists/extract_ids_nod5.txt} && echo PRECHECK_OK || echo PRECHECK_FAIL
