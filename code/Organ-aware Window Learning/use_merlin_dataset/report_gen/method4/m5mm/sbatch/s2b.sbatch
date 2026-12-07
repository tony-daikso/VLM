#!/bin/bash
#SBATCH -J m5_s2b
#SBATCH -p p01
#SBATCH --gres=gpu:h100:1
#SBATCH -x cnode2-001
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH --array=0-39%16
#SBATCH -o /mnt/home/tony.tu/Tony/merlin_m4/logs/slurm/%x_%A_%a.out
# S2b (GPU): embeddings of the shard's crops (units5/<g>/crops_s<i>/ -> units5/<g>/emb/<id>.npz, emb [K,R,W,896]).  nu_extract.py is used for
# ALL groups: it takes the region count from the crop file (ru_extract.py hard-codes 4 regions for its all-absent zero-fill, wrong for
# bd / go / frp / gs / ath).  Crops are NOT consumed/deleted here (clean_crops.sh after validation; ath crops stay until S3 nu_hufeat).
# Chain: sbatch --dependency=aftercorr:<S2a jobid> s2b.sbatch
# ath / gs windows verified 2026-11-30 (WINDOWS_VERIFIED defaults to 1; see windows.inc.sh)
set -uo pipefail
source /mnt/home/tony.tu/Tony/merlin_m4/code/m5mm/sbatch/env5.sh
source $M5/code/m5mm/sbatch/windows.inc.sh
mk_shard; I=$SLURM_ARRAY_TASK_ID
check_windows_verified || exit 91
IDS=$(SHARD_IDS)
gpu_log_start s2b
rc=0
ext() {  # group  extra-windows...
  local g=$1; shift
  local ex=(); [ $# -gt 0 ] && ex=(--extra "$@")
  echo "[$(date +%T)] extract $g ${ex[*]:-}"
  $PY $RU/nu_extract.py --crops $M5/units5/$g/crops_s$I --out $M5/units5/$g/emb --ts-model-dir $TS \
      --windows $CODE/mw_exp/windows.yaml "${ex[@]}" --ids $IDS --vram-gb 20 --threads 4 > $LOGS/ext_${g}_s$I.log 2>&1 || { echo "extract $g FAILED"; rc=1; }
}
ext hydronephrosis
ext ascites
ext free_air $EXTRA_FA
ext atherosclerosis $EXTRA_ATH
ext gallstones $EXTRA_GS
ext bile_duct_r2
ext bowel_obstruction_r2
ext fracture_pelvis_r2
echo "[$(date +%T)] extract rlq"
$PY $CODE/mw_exp/outputs_final/appendicitis_rlq_unit/scripts/rlq_extract.py --crops $M5/units5/rlq/crops_s$I --out $M5/units5/rlq/emb \
    --ids $IDS --device cuda --config $CFG --ts-model-dir $TS > $LOGS/ext_rlq_s$I.log 2>&1 || { echo "extract rlq FAILED"; rc=1; }
for f in $LOGS/ext_*_s$I.log; do grep -q "^ERR" $f && { echo "ERR lines in $f"; rc=1; }; done
gpu_log_end "m5 S2b shard $I/$NSHARD rc=$rc"
$PY $SRC5/validate_stage.py --stage s2b --root $M5 --shard $I/$NSHARD || rc=1
exit $rc
