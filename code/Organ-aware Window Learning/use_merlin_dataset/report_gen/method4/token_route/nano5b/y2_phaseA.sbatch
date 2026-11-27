#!/bin/bash
#SBATCH -J m4tr_y2A
#SBATCH -A MST113181
#SBATCH -p dev
#SBATCH --gres=gpu:1
#SBATCH -c 12
#SBATCH -t 01:05:00
#SBATCH -o /work/u3254574/Tony/VLM/OWL/report_gen/m4/token_route/logs/slurm_%j.out
# Arm Y2 phase A (1 H100, budget <= 1 GPU-h): tokenizer-only screen. Stage 1 (LLM frozen, plain LM loss, lr 1e-3
# cosine, batch 4x4) shortened to STEPS (default 250 of the full 956) for each variant, then L0 extraction (tokenizer
# output = hidden_states[0] at the image positions; no LLM) of the probe subset for the variants + the X-arm S1 tokenizer
# + raw OWL. Code: code_Y2/ (tok_mode / q_cap / mean_skip). Outputs runs/Y2A/S1_<v>/, probe/l0_Y2A/<name>/.
# usage: sbatch [--export=ALL,VARIANTS="res q6 q6res raw",STEPS=250] y2_phaseA.sbatch     (val only; test never read)
#   second screen 11-24: VARIANTS="tokskip base" L0OUT=$W/probe/l0_Y2A2 L0EXTRA=" " (S1 / raw OWL already extracted)
source /work/u3254574/Tony/VLM/OWL/report_gen/m4/token_route/sbatch/env.sh
CODE=$W/code_Y2
cd $CODE
precheck || exit 1
gpu_log_start
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
VARIANTS=${VARIANTS:-"res q6 q6res raw"}; STEPS=${STEPS:-250}
R=$RUNS/Y2A; mkdir -p $R
vargs() { case "$1" in
  res)   echo "--mean-skip --max-len 1536";;
  q6)    echo "--q-cap 6 --max-len 1792";;
  q6res) echo "--q-cap 6 --mean-skip --max-len 1792";;
  raw)   echo "--tok-mode raw --max-len 2560";;
  tokskip) echo "--tok-skip --max-len 1536";;
  base)  echo "--max-len 1536";;                       # X-arm tokenizer, same short schedule (fair reference)
  *) return 1;; esac; }
DONE=""
for v in $VARIANTS; do
  if [ -f $R/S1_$v/final/manifest.json ]; then echo "[skip] $v"; DONE="$DONE $v"; continue; fi
  echo "[start] $v $(date)"
  $PY train_tr.py --stage 1 --arm S1_$v --llm $MODEL --root $DATA --out $R/S1_$v --micro-bs 4 --grad-accum 4 \
     --max-steps $STEPS --log-every 10 --num-workers 8 --no-cudnn-sdp --no-grad-ckpt $(vargs $v) \
     > $LOGS/Y2A_${v}_${SLURM_JOB_ID}.log 2>&1 &
  P=$!; wait $P; RC=$?; echo "[end] $v rc $RC $(date)"; tail -3 $LOGS/Y2A_${v}_${SLURM_JOB_ID}.log
  [ $RC = 0 ] && DONE="$DONE $v"
done
RA=""; for v in $DONE; do RA="$RA --run $v=$R/S1_$v/final"; done
echo "[l0] start $(date)"
L0OUT=${L0OUT:-$W/probe/l0_Y2A}; L0EXTRA=${L0EXTRA:-"--run S1=$RUNS/S1/final --raw"}
$PY l0_extract.py --root $DATA --cases $W/probe/probe/cases.npz --out $L0OUT $L0EXTRA $RA \
   > $LOGS/Y2A_l0_${SLURM_JOB_ID}.log 2>&1 &
P=$!; wait $P; echo "[l0] rc $? $(date)"; tail -3 $LOGS/Y2A_l0_${SLURM_JOB_ID}.log
gpu_log_end "m4 token_route Y2 phase A: S1 x $STEPS steps ($DONE) + L0 extract"
echo ALLDONE
