#!/bin/bash
#SBATCH -J m4tr_par
#SBATCH -A MST113181
#SBATCH -p normal
#SBATCH --gres=gpu:3
#SBATCH -c 30
#SBATCH -t 02:00:00
#SBATCH -o /work/u3254574/Tony/VLM/OWL/report_gen/m4/token_route/logs/slurm_%j.out
# Merlin method 4 token_route: X1, X2, X3 at the same time, one arm per H100, all from the shared Stage 1 adapter.
# Stage 1 must be done first (it runs on 1 GPU; running it inside this 3-GPU job would leave 2 GPUs idle and billed):
#   j=$(sbatch --parsable -t 00:50:00 --export=ALL,ARMS=S1 run_seq_1gpu.sbatch); sbatch --dependency=afterok:$j run_par_3gpu.sbatch
# -t from fix check 496202: each X arm 1,912 steps x 2.23 s = 1.2 h + 2 val evals / saves ~1.25 h (x1.6); S1 job -t 00:50:00.
source /work/u3254574/Tony/VLM/OWL/report_gen/m4/token_route/sbatch/env.sh
source $W/sbatch/arms.sh
cd $CODE
precheck || exit 1
[ -f $S1_ADAPTER ] || { echo "Stage 1 tokenizer missing: $S1_ADAPTER"; exit 1; }
gpu_log_start
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
ARMS=${ARMS:-"X1 X2 X3"}
PIDS=""; g=0
for a in $ARMS; do
  CUDA_VISIBLE_DEVICES=$g run_arm $a > $LOGS/par_${a}_${SLURM_JOB_ID}.status 2>&1 &
  PIDS="$PIDS $!"; g=$((g + 1))
done
wait $PIDS   # only the workers (a bare wait would also wait for the nvidia-smi logger -> job idles until the time limit)
cat $LOGS/par_*_${SLURM_JOB_ID}.status
gpu_log_end "m4 token_route 3-GPU parallel: $ARMS"
echo ALLDONE
