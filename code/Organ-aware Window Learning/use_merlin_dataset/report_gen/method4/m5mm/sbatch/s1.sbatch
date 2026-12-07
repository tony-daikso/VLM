#!/bin/bash
#SBATCH -J m5_s1
#SBATCH -p p01
#SBATCH --gres=gpu:h100:1
#SBATCH -x cnode2-001
#SBATCH -c 12
#SBATCH --mem=96G
#SBATCH --array=0-39%16
#SBATCH -o /mnt/home/tony.tu/Tony/merlin_m4/logs/slurm/%x_%A_%a.out
# S1: TS --fast + prep + patches (worker5) + organ3 / bone3 / rib3 embeddings, shard ids[i::40] of ids_trval.txt, 1 H100 per task.
# S1_K chains share the GPU (default 1; benchmark first: submit `--array=0-0` with the 100-id list, log util, raise K if util < 70%).
# usage: sbatch s1.sbatch                     (full)       |   sbatch --array=0-0 s1.sbatch   (benchmark shard)
#        S1_K=4 sbatch --export=ALL,S1_K=4 s1.sbatch        failed shards: sbatch --array=3,17 s1.sbatch  (resumable: existing outputs skipped)
set -uo pipefail
source /mnt/home/tony.tu/Tony/merlin_m4/code/m5mm/sbatch/env5.sh
mk_shard
K=${S1_K:-1}; I=$SLURM_ARRAY_TASK_ID
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
gpu_log_start s1
pids=()
for j in $(seq 0 $((K-1))); do
  $PY $SRC5/shard_ids.py --ids $(SHARD_IDS) --shard 0/1 --sub $j/$K --out $LOGS/ids/shard_${I}of${NSHARD}_k$j.txt >/dev/null
  bash $M5/code/m5mm/sbatch/s1_sub.sh $LOGS/ids/shard_${I}of${NSHARD}_k$j.txt t${I}_k$j > $LOGS/s1_${SLURM_ARRAY_JOB_ID}_${I}_k$j.log 2>&1 &
  pids+=($!)
done
rc=0; for p in "${pids[@]}"; do wait $p || rc=1; done
gpu_log_end "m5 S1 shard $I/$NSHARD K=$K rc=$rc"
# per-shard acceptance: a failing shard exits non-zero so --dependency=aftercorr does not start the next stage for it
for st in s1a s1b s1c; do $PY $SRC5/validate_stage.py --stage $st --root $M5 --shard $I/$NSHARD || rc=1; done
exit $rc
