#!/bin/bash
# (11-07 18:1x) v15 seed 4 died with CUDA OOM (GPU filled by other jobs). Replaces the remaining resume2 GPU chain loops:
# same `cg_frac.py v15|L <seed>` commands, but each seed waits for >= 6 GB free GPU memory and is retried on failure.
# usage: frac_gpu_chain2.sh KIND RUNNING_PID "remaining seeds" CHAINLOG DONE_TAG
cd ~/Desktop/Tony/VLM/OWL/cg10k_nc; P=~/miniconda3/envs/radar/bin/python
K=$1; RP=$2; SEEDS="$3"; CL=$4; TAG=$5
logf(){ [ $K = v15 ] && echo frac/logs/v15_oof_$1.log || echo frac/logs/L_oof_$1.log; }
ok(){ f=$(logf $1); [ -f $f ] && ! grep -q Traceback $f; }
while kill -0 $RP 2>/dev/null; do sleep 30; done
cur=$(ps -o args= -p $RP 2>/dev/null); first=$(grep -o "seed [0-9]" /dev/null)   # (running seed checked below)
todo=""; for s in $6; do ok $s || todo="$todo $s"; done      # $6 = seeds already run (incl. the running one): redo failed
todo="$todo $SEEDS"
echo "$(date +%T) chain2 $K todo:$todo"
for s in $todo; do
  for try in 1 2 3 4 5; do
    until [ $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1) -gt 6000 ]; do sleep 60; done
    r=$($P cg_frac.py $K $s | tail -1); echo "$(date +%T) $K $s try $try: $r"
    [ "$r" = "rc 0" ] && ok $s && break
    [ $try = 5 ] && { echo "${TAG%_DONE}_FAILED seed $s"; exit 1; }
    sleep 180
  done
done
echo $TAG
