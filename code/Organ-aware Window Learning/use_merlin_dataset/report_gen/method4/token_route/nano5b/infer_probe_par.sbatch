#!/bin/bash
#SBATCH -J m4tr_infp
#SBATCH -A MST113181
#SBATCH -p normal
#SBATCH --gres=gpu:2
#SBATCH -c 16
#SBATCH -t 00:30:00
#SBATCH -o /work/u3254574/Tony/VLM/OWL/report_gen/m4/token_route/logs/slurm_%j.out
# Same steps as infer_probe_arm.sbatch, several arms in ONE job, one GPU per arm in parallel (the normal-partition QOS
# allows only 2 running jobs per user and d117full holds one). GPU count in --gres must equal the number of ARMS.
# usage: sbatch --export=ALL,ARMS="X2 X3" infer_probe_par.sbatch
source /work/u3254574/Tony/VLM/OWL/report_gen/m4/token_route/sbatch/env.sh
cd $CODE
precheck || exit 1
[ -f $DATA/data/val600.jsonl ] && [ "$(wc -l < $DATA/data/val600.jsonl)" = 600 ] || { echo "val600.jsonl missing"; exit 1; }
gpu_log_start
ARMS=${ARMS:?ARMS}; BS=${BS:-32}
one_arm() {   # $1 arm, $2 GPU index
  local ARM=$1 O=$W/infer/val600/$1 PR=$W/probe AUX=""
  export CUDA_VISIBLE_DEVICES=$2
  mkdir -p $O $PR/hs
  [ -f $RUNS/$ARM/best/aux_heads.pt ] && AUX="--aux-out $O/aux_val600.npz"
  echo "[infer] $ARM gpu $2 start $(date)"
  $PY infer_tr.py --llm $MODEL --run $RUNS/$ARM/best --root $DATA --data $DATA/data/val600.jsonl --batch $BS \
     --num-workers 4 --no-cudnn-sdp --out $O/gen_val600.jsonl $AUX 2>&1 | while IFS= read -r l; do echo "$(date +%s) $l"; done > $O/infer.log
  echo "[infer] $ARM done $(date) rows $(grep -c . $O/gen_val600.jsonl)"
  $PY $PR/code/probe/extract_units.py --builder $PR/code/probe/builders/token_route.py --run $RUNS/$ARM/best \
     --prompts $DATA/data/prompts_trval.jsonl --cases $PR/probe/cases.npz --llm $MODEL --out $PR/hs/$ARM \
     --code $CODE --layout auto --batch 16 --opt root=$DATA --opt no_cudnn_sdp=1 > $PR/hs/${ARM}_extract.log 2>&1
  echo "[probe] $ARM rc $? $(date)"; tail -2 $PR/hs/${ARM}_extract.log
}
PIDS=""; i=0
for a in $ARMS; do one_arm $a $i > $LOGS/infp_${a}_${SLURM_JOB_ID}.log 2>&1 & PIDS="$PIDS $!"; i=$((i + 1)); done
for p in $PIDS; do wait $p; done
cat $LOGS/infp_*_${SLURM_JOB_ID}.log | grep -v Warning
gpu_log_end "m4 token_route $ARMS parallel: val600 infer bs $BS + probe fwd"
echo ALLDONE
