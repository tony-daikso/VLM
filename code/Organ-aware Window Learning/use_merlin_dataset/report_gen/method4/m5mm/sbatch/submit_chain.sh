#!/bin/bash
# Submit S1 -> S2a -> S2b -> S3 -> S4 as chained Slurm arrays (run on taipei1:  bash -lc "module load slurm/slurm/26.05; bash submit_chain.sh").
# Task i of a stage starts only after task i of the previous stage exited 0 (--dependency=aftercorr), and every task ends with its own
# shard-level acceptance (validate_stage.py --shard), so a bad shard stops its own chain only.  Concurrency cap %16 per array.
# NOT submitted automatically by anything: the person running this decides (benchmark first with BENCH=1).
# usage: [BENCH=1] [ARRAY=0-39%16] [WINDOWS_VERIFIED=1] VENV_ACTIVATE="source ..." bash submit_chain.sh [stages...]   (default: s1 s2a s2b s3 s4)
set -euo pipefail
D=$(cd "$(dirname "$0")" && pwd)
ARRAY=${ARRAY:-0-39%16}
[ "${BENCH:-0}" = 1 ] && ARRAY=0-0
EXP="ALL,NSHARD=${NSHARD:-40},WINDOWS_VERIFIED=${WINDOWS_VERIFIED:-1}"
[ -n "${VENV_ACTIVATE:-}" ] && EXP="$EXP,VENV_ACTIVATE=$VENV_ACTIVATE"   # NB: commas inside VENV_ACTIVATE break --export; put it in ~/.bashrc instead if it has any
STAGES=${*:-"s1 s2a s2b s3 s4"}   # s0 is submitted separately (needs raw/), then s1 with --dependency afterok if wanted
prev=""
declare -A FILE=([s0]=s0.sbatch [s1]=s1.sbatch [s2a]=s2a.sbatch [s2b]=s2b.sbatch [s3]=s3.sbatch [s4]=s4.sbatch)
for st in $STAGES; do
  dep=(); [ -n "$prev" ] && dep=(--dependency=aftercorr:$prev)
  jid=$(sbatch --parsable --array=$ARRAY --export="$EXP" "${dep[@]}" $D/${FILE[$st]})
  echo "$st -> job $jid  (array $ARRAY, dependency ${prev:-none})"
  prev=$jid
done
