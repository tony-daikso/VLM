#!/bin/bash
#SBATCH -J m5_s2a
#SBATCH -p p01
#SBATCH -x cnode2-001
#SBATCH -c 12
#SBATCH --mem=48G
#SBATCH --array=0-39%16
#SBATCH -o /mnt/home/tony.tu/Tony/merlin_m4/logs/slurm/%x_%A_%a.out
# S2a (CPU): region-unit crops of the shard from ts5/{prep,masks}: 9 groups.  Crops go to units5/<group>/crops_s<i>/ (one dir per shard so
# the scripts' <crops>_info.jsonl appends never collide).  No GPU requested: U5 (does p01 accept CPU-only jobs?) is unverified -- if sbatch
# rejects it, submit with  sbatch --gres=gpu:h100:1 s2a.sbatch  (the task then idles the card: prefer s2.sbatch, the combined crop+extract task).
# Chain: sbatch --dependency=aftercorr:<S1 jobid> s2a.sbatch     (task i starts only when S1 task i passed its own validation)
set -uo pipefail
source /mnt/home/tony.tu/Tony/merlin_m4/code/m5mm/sbatch/env5.sh
mk_shard; I=$SLURM_ARRAY_TASK_ID; NP=${SLURM_CPUS_PER_TASK:-12}
source $M5/code/m5mm/sbatch/crops.inc.sh
rc=0
run_crops $(SHARD_IDS) $I $NP || rc=1
$PY $SRC5/validate_stage.py --stage s2a --root $M5 --shard $I/$NSHARD || rc=1
exit $rc
