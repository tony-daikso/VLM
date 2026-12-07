#!/bin/bash
#SBATCH -J m5_s0
#SBATCH -p p01
#SBATCH -x cnode2-001
#SBATCH -c 12
#SBATCH --mem=48G
#SBATCH --array=0-39%16
#SBATCH -o /mnt/home/tony.tu/Tony/merlin_m4/logs/slurm/%x_%A_%a.out
# S0 (CPU): raw Merlin CT -> simulated 5 mm vol5/<id>.npz (a5_prep_merlin.py, boxcar slab; algorithm identical to CT-RATE a5_prep, see selftest_merlin.py).
# Input: $M5/raw/<id>.nii.gz (raw CT already on taipei1; the download itself is NOT in this folder).  Shard = ids[i::N] of ids_trval.txt.
# Disk: delete raw/<id>.nii.gz only after global s0 validation passed (never in this script).  CPU-only: see s2a.sbatch about U5.
set -uo pipefail
source /mnt/home/tony.tu/Tony/merlin_m4/code/m5mm/sbatch/env5.sh
mk_shard; I=$SLURM_ARRAY_TASK_ID
export M5_MERLIN=$M5/raw   # raw CT as downloaded (dl/run_dl.sh writes raw/<id>.nii.gz)
export A5_INPLANE_BIN=1
mkdir -p $M5/vol5
rc=0
$PY $SRC5/../a5_prep_merlin.py --ids-file $(SHARD_IDS) --split-csv $LISTS/split_trval.csv --out-dir $M5/vol5 --workers ${S0_WORKERS:-8} \
    --tag s$I --log $LOGS/prep5_log_s$I.csv || echo "a5_prep_merlin exit $? (failed cases are logged above; acceptance below decides)"
# up to 0.2% of S0 may fail (corrupt raw files): they are listed, the run is not blocked by them (--allow-missing is per shard: 1)
$PY $SRC5/validate_stage.py --stage s0 --root $M5 --shard $I/$NSHARD --allow-missing 1 || rc=1
exit $rc
