#!/bin/bash
#SBATCH -J m5_s3
#SBATCH -p p01
#SBATCH -x cnode2-001
#SBATCH -c 12
#SBATCH --mem=48G
#SBATCH --array=0-39%16
#SBATCH -o /mnt/home/tony.tu/Tony/merlin_m4/logs/slurm/%x_%A_%a.out
# S3 (CPU): measurements of the shard from ts5/{prep,masks} (+ the atherosclerosis crops): aaa_geom.py, sp_geom.py, bd_hu.py, nu_hufeat.py.
# Scripts are the thin-run ones, unchanged; they only see 5 mm-derived prep / masks.  Outputs feat5/parts/<name>_s<i>.csv; after all shards:
#   python $SRC5/merge_measure.py --root $M5  ->  feat5/{aaa_geom,sp_geom,bd_hu,hu_feats,measure_trval}.csv
# CPU-only: see s2a.sbatch about U5 (add --gres=gpu:h100:1 only if p01 rejects it).  aaa/sp/bd_hu need only S1, hu_feats needs S2a (ath crops):
#   sbatch --dependency=aftercorr:<S2a jobid> s3.sbatch   (S2a implies S1).
# NOTE (DESIGN U4): bd_hu.py is the slow ball-dilation version (~14 s/case); the faster EDT version that produced hu_all_final.csv is not in the repo.
# NOTE: ath crops (units5/atherosclerosis/crops_s*) must not be deleted before this stage has finished (nu_hufeat reads them).
set -uo pipefail
source /mnt/home/tony.tu/Tony/merlin_m4/code/m5mm/sbatch/env5.sh
mk_shard; I=$SLURM_ARRAY_TASK_ID; NP=${SLURM_CPUS_PER_TASK:-12}
IDS=$(SHARD_IDS); P=$M5/feat5/parts; mkdir -p $P
rc=0
run() { local name=$1; shift; echo "[$(date +%T)] $name"; nice -n 5 "$@" > $LOGS/s3_${name}_s$I.log 2>&1 || { echo "$name FAILED"; rc=1; }; }
[ -s $P/aaa_geom_s$I.csv ] || run aaa_geom $PY $ANA/analysis_aaa/scripts/aaa_geom.py $IDS $M5/ts5/prep $M5/ts5/masks $P/aaa_geom_s$I.csv $NP
[ -s $P/sp_geom_s$I.csv ]  || run sp_geom  $PY $ANA/analysis_splenomegaly/scripts/sp_geom.py $IDS $M5/ts5/prep $M5/ts5/masks $P/sp_geom_s$I.csv $NP
[ -s $P/bd_hu_s$I.csv ]    || run bd_hu    $PY $ANA/analysis_biliary/scripts/bd_hu.py $IDS $M5/ts5/prep $M5/ts5/masks $P/bd_hu_s$I.csv $NP
[ -s $P/hu_feats_s$I.csv ] || run hu_feats $PY $RU/nu_hufeat.py $M5/units5/atherosclerosis/crops_s$I $P/hu_feats_s$I.csv
$PY $SRC5/validate_stage.py --stage s3 --root $M5 --shard $I/$NSHARD || rc=1
exit $rc
