#!/bin/bash
#SBATCH -J m5_s5
#SBATCH -p p01
#SBATCH -x cnode2-001
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -o /mnt/home/tony.tu/Tony/merlin_m4/logs/slurm/%x_%A_%a.out
# S5 (CPU only, no GPU): STAGE=a (array 0-39, ids[i::40]) | b (single job, all 14 heads) | c (seconds).  See S5_README.md.
#   sbatch --array=0-39%16 --export=ALL,STAGE=a s5.sbatch      sbatch --dependency=afterok:<a> --export=ALL,STAGE=b s5.sbatch
# smoke: OUT=/path IDS_FILE=/path/ids.txt NSHARD_S5=4 (a uses --shard $SLURM_ARRAY_TASK_ID/$NSHARD_S5 --ids-file --out $OUT/s5feat)
set -uo pipefail
export M5=${M5:-/mnt/home/tony.tu/Tony/merlin_m4} M5_ROOT=${M5_ROOT:-/mnt/home/tony.tu/Tony/merlin_m4}
source $M5/env/m5/bin/activate
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8} OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8} MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8} PYTHONUNBUFFERED=1
S5=$M5/code/m5mm
OUT=${OUT:-$M5/oof5}; N=${NSHARD_S5:-40}
EXTRA_A=""; [ -n "${IDS_FILE:-}" ] && EXTRA_A="--ids-file $IDS_FILE"
case "${STAGE:?set STAGE=a|b|c}" in
  a) python $S5/s5a_feats.py --root $M5 --shard ${SLURM_ARRAY_TASK_ID:?array}/$N --out $OUT/s5feat $EXTRA_A ;;
  b) python $S5/s5b_heads.py --root $M5 --out $OUT --feat-dir $OUT/s5feat ${S5B_ARGS:-} ;;
  c) python $S5/s5c_post.py --root $M5 --oof $OUT ${S5C_ARGS:-} ;;
esac
