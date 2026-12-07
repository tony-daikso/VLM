#!/bin/bash
#SBATCH -J m5_s4
#SBATCH -p p01
#SBATCH -x cnode2-001
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH --array=0-39%16
#SBATCH -o /mnt/home/tony.tu/Tony/merlin_m4/logs/slurm/%x_%A_%a.out
# S4 (CPU): pack the shard's features into feat5/main/<id>.npz (tok fp16 [914,448] + mask).  Needs S1b/S1c (owl5) and S2b (units5/*/emb) of the
# same shard:  sbatch --dependency=aftercorr:<S2b jobid> s4.sbatch.   After all shards:  bash finalize_s4.sh  (manifest + global validation).
set -uo pipefail
source /mnt/home/tony.tu/Tony/merlin_m4/code/m5mm/sbatch/env5.sh
I=$SLURM_ARRAY_TASK_ID
rc=0
$PY $SRC5/pack_features5.py --root $M5 --mw-dir $CODE/mw_exp --shard $I/$NSHARD || rc=1
$PY $SRC5/validate_stage.py --stage s4 --root $M5 --shard $I/$NSHARD || rc=1
exit $rc
