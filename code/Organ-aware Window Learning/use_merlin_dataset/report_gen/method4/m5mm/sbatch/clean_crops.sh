#!/bin/bash
# Delete region-unit crops after BOTH s2b global validation passed and (for atherosclerosis) s3 hu_feats is merged.  Never run before.
# usage: bash clean_crops.sh            (all groups except atherosclerosis)      bash clean_crops.sh --ath   (also atherosclerosis)
set -euo pipefail
source $(dirname "$0")/env5.sh
[ -f $LOGS/DONE_s2b.json ] || { echo "global s2b validation has not passed (logs/DONE_s2b.json missing)"; exit 1; }
for g in hydronephrosis ascites free_air gallstones bile_duct_r2 bowel_obstruction_r2 fracture_pelvis_r2 rlq; do rm -rf $M5/units5/$g/crops_s*/ ; done
if [ "${1:-}" = "--ath" ]; then
  [ -f $M5/feat5/hu_feats.csv ] || { echo "feat5/hu_feats.csv missing: S3 not merged"; exit 1; }
  rm -rf $M5/units5/atherosclerosis/crops_s*/
fi
echo CLEAN_DONE
