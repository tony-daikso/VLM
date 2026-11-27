#!/bin/bash
#SBATCH -J m4tr_prof
#SBATCH -A MST113181
#SBATCH -p dev
#SBATCH --gres=gpu:1
#SBATCH -c 12
#SBATCH -t 00:15:00
#SBATCH -o /work/u3254574/Tony/VLM/OWL/report_gen/m4/token_route/logs/slurm_%j.out
# step-time profile of the X2 setup (micro-bs 8 x accum 2), see prof_tr.py; uses the throw-away bench S1 tokenizer.
source /work/u3254574/Tony/VLM/OWL/report_gen/m4/token_route/sbatch/env.sh
precheck || exit 1
T_JOB0=$(date +%s)
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv,noheader,nounits -l 1 > $LOGS/gpu_${SLURM_JOB_ID}.csv &
GPULOG_PID=$!
$PY $W/sbatch/prof_tr.py --code $CODE --root $DATA --llm $MODEL --init $RUNS/bench_495951/S1/final \
   --steps ${STEPS:-6} --configs ${CONFIGS:-8_on,8_off,4_off} ${PROF_EXTRA} > $LOGS/prof_${SLURM_JOB_ID}.log 2>&1 &
P=$!; wait $P; echo "prof rc $?"
gpu_log_end "m4 token_route step-time profile"
grep -v Warning $LOGS/prof_${SLURM_JOB_ID}.log | grep -E "^\[|cpus|attn|PROF|profile" 
echo ALLDONE
