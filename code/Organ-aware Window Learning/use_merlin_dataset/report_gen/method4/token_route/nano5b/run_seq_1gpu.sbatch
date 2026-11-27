#!/bin/bash
#SBATCH -J m4tr_seq
#SBATCH -A MST113181
#SBATCH -p normal
#SBATCH --gres=gpu:1
#SBATCH -c 12
#SBATCH -t 06:30:00
#SBATCH -o /work/u3254574/Tony/VLM/OWL/report_gen/m4/token_route/logs/slurm_%j.out
# Merlin method 4 token_route on ONE H100: Stage 1 (shared) -> X1 -> X2 -> X3 in sequence (ARMS overrides the list).
# Resumable: an arm whose runs/<arm>/final/manifest.json exists is skipped. -t from fix check 496202 (H100, 4x4, --no-cudnn-sdp --no-grad-ckpt): S1 956 steps x 1.52 s = 0.4 h, each X arm 1,912 steps x 2.23 s = 1.2 h -> ~4.3 h with evals/saves (x1.5).
# usage: sbatch run_seq_1gpu.sbatch                         (S1 X1 X2 X3)
#        sbatch --export=ALL,ARMS=S1 run_seq_1gpu.sbatch     (Stage 1 only, before run_par_3gpu.sbatch)
source /work/u3254574/Tony/VLM/OWL/report_gen/m4/token_route/sbatch/env.sh
source $W/sbatch/arms.sh
cd $CODE
precheck || exit 1
gpu_log_start
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
ARMS=${ARMS:-"S1 X1 X2 X3"}
DONE=""
for a in $ARMS; do
  run_arm $a &                      # background + wait on this pid only (never a bare wait while the logger runs)
  P=$!; wait $P; RC=$?
  if [ $RC != 0 ]; then echo "arm $a failed rc $RC -> stop"; tail -20 $LOGS/${a}_${SLURM_JOB_ID}.log; break; fi
  DONE="$DONE $a"
done
gpu_log_end "m4 token_route 1-GPU seq:$DONE (asked: $ARMS)"
echo ALLDONE
