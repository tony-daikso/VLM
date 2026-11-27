# Arm definitions for the token_route runs (sourced after env.sh). Uses the code agent's entry points:
#   code/train_stage1.sh ROOT RUNS LLM [extra]   (1 epoch)      code/train_X{1,2,3}.sh ROOT RUNS LLM [extra]  (2 epochs, from RUNS/S1/final)
# env read by those scripts: PY, MICRO_BS, GRAD_ACCUM (effective batch MICRO_BS x GRAD_ACCUM = 16), AUX_W (X2/X3 0.5).
# Coordinator decision 11-24: X2 and X3 use --aux-fx-other neg (train_tr.py default would be case).
export PY MICRO_BS=${MICRO_BS:-4} GRAD_ACCUM=${GRAD_ACCUM:-4}   # = code default (batch 16)
# Speed fix 11-24 (profile 496171/496184, check 496202): cuDNN SDPA re-planned for every new padded length (GPU idle
# ~70%); --no-cudnn-sdp (flash / mem-efficient SDPA, same math) + --no-grad-ckpt (H100 has room: peak 56.8 GB, longest
# batch 64.6 GB): X2 9.10 -> 2.23 s/step, util 32% -> 93%; S1 1.52 s/step. Loss steps 1-10 vs orig: max |diff| 0.010.
FAST="--no-cudnn-sdp --no-grad-ckpt"
NUMW=${NUMW:-8}
S1_SH=$CODE/train_stage1.sh
S1_EXTRA="--num-workers $NUMW $FAST"
X1_EXTRA="--num-workers $NUMW $FAST"
X2_EXTRA="--num-workers $NUMW $FAST --aux-fx-other neg"
X3_EXTRA="--num-workers $NUMW $FAST --aux-fx-other neg"
S1_ADAPTER=$RUNS/S1/final/unit_tokenizer.pt
arm_sh()    { case "$1" in S1) echo $CODE/train_stage1.sh;; X1|X2|X3) echo $CODE/train_$1.sh;; *) return 1;; esac; }
arm_extra() { case "$1" in S1) echo "$S1_EXTRA";; X1) echo "$X1_EXTRA";; X2) echo "$X2_EXTRA";; X3) echo "$X3_EXTRA";; esac; }
# run one arm on the GPU currently visible; an arm whose final/manifest.json exists is skipped (resubmit = resume
# at arm granularity; a half-finished arm restarts from its beginning: move its folder away first, log.csv appends)
run_arm() {   # $1 = S1|X1|X2|X3
  local a=$1
  if [ -f $RUNS/$a/final/manifest.json ] && [ -z "$FORCE" ]; then echo "[skip] $a already has final/"; return 0; fi
  echo "[start] $a $(date) gpu=$CUDA_VISIBLE_DEVICES mbs=$MICRO_BS ga=$GRAD_ACCUM"
  bash $(arm_sh $a) $DATA $RUNS $MODEL $(arm_extra $a) > $LOGS/${a}_${SLURM_JOB_ID}.log 2>&1
  local rc=$?; echo "[end] $a rc=$rc $(date)"; return $rc
}
