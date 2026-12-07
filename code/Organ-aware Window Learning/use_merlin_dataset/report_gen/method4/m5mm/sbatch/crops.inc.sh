# sourced: run_crops IDS_FILE SHARD_INDEX NPROC  -> units5/<group>/crops_s<I>/<id>.npz for the 9 region-unit groups.
# Pairs "prep:mask" = ts5/prep:ts5/masks (same 3 mm grid; worker5 guarantees it).  GS6_SEG is unset (env5.sh) and re-checked here.
# group dir | script | unit arg
CROP_SPECS=(
  "hydronephrosis|ru_crop.py|hn"
  "ascites|ru_crop.py|asc"
  "free_air|ru_crop.py|fa"
  "atherosclerosis|nu_crop.py|ath"
  "gallstones|nu_crop.py|gs"
  "bile_duct_r2|no_crop.py|bd"
  "bowel_obstruction_r2|no_crop.py|go"
  "fracture_pelvis_r2|no_crop.py|frp"
)
run_crops() {
  local ids=$1 i=$2 np=$3 rc=0 spec g sc u
  [ -z "${GS6_SEG:-}" ] || { echo "GS6_SEG must not be set (thin-derived 1.5 mm gallbladder re-segmentation)"; return 1; }
  for spec in "${CROP_SPECS[@]}"; do
    IFS='|' read -r g sc u <<<"$spec"
    mkdir -p $M5/units5/$g
    echo "[$(date +%T)] crop $g ($sc $u)"
    nice -n 5 $PY $RU/$sc $u $ids $M5/units5/$g/crops_s$i $np $M5/ts5/prep:$M5/ts5/masks > $LOGS/crop_${g}_s$i.log 2>&1 || { echo "crop $g FAILED"; rc=1; }
  done
  mkdir -p $M5/units5/rlq
  echo "[$(date +%T)] crop rlq"
  nice -n 5 $PY $CODE/mw_exp/outputs_final/appendicitis_rlq_unit/scripts/rlq_crop.py $ids $M5/units5/rlq/crops_s$i $np \
      $M5/ts5/prep:$M5/ts5/masks > $LOGS/crop_rlq_s$i.log 2>&1 || { echo "crop rlq FAILED"; rc=1; }
  return $rc
}
