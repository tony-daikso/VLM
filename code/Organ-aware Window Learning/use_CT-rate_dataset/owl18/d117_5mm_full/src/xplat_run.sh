#!/bin/bash
# d117_5mm_full cross-platform consistency: pause the production free runner on this GPU (STOP_<prodtag>), run the same 40 crop5 packs
# through f_extract into <X>/<plat>, then CPU quant (f_quant, HU from the same packs). The free runner treats this process as foreign
# and resumes by itself once it exits.   usage: xplat_run.sh <env file> <prod tag> <X dir> <plat>
source "$1"; PT=$2; X=$3; PL=$4
cd "$SRC"
PROD_OUT=$F_OUT
touch "$PROD_OUT/STOP_$PT"
echo "$(date '+%F %T') STOP_$PT touched; waiting for production f_extract to exit"
while pgrep -f "^$PY -B f_extract.py --ids-file .* --tag $PT" > /dev/null; do sleep 3; done
echo "$(date '+%F %T') production paused; start xplat $PL"
export F_OUT=$X/$PL F_STAGEC=$X/crop5
$PY -B f_extract.py --ids-file "$X/ids.txt" --tag xplat_$PL --io-workers 2
echo "$(date '+%F %T') extract done; quant"
$PY -B f_quant.py --ids-file "$X/ids.txt" --workers 4
if [ -n "$5" ]; then export F_OUT=$X/$5; $PY -B f_quant.py --ids-file "$X/ids.txt" --workers 4; fi
echo "$(date '+%F %T') XPLAT_DONE $PL"
