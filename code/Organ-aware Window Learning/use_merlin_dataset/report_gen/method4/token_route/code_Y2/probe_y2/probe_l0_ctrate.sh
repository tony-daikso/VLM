#!/bin/bash
# Arm Y2, CPU probe step on CT-rate (Spark RAM is held by the Qwen container): the unchanged probe.py / summarize.py
# (copied from token_route_eval/code/probe, sub protocol, PCA 256, same cases.npz / labels / OWL reference scores) on
# readouts in <E>/probe/<SET>/l0/<name>/{kid,vert,ids}.npy.  Readout index: Y2A tokenizer runs 0 = last, 1 = mean;
# raw_* 0.  For layer-probe sets (Y2 phase B) use mode "layers": names = "<dir>:<tag prefix>", index = layer slot.
# usage: SET=Y2A bash probe_l0_ctrate.sh <name> ...            SET=Y2 MODE=layers bash probe_l0_ctrate.sh last:Y2 mean:Y2mean
set -uo pipefail
E=${E:-/media/daikso/Tony/VLM/OWL/report_gen/m4/token_route_eval_y2}
PY=${PY:-/home/daikso/miniconda3/envs/radar/bin/python}
SET=${SET:-Y2A}; MODE=${MODE:-l0}
D=$E/probe/$SET; O=$D/results; mkdir -p $O
export OMP_NUM_THREADS=${THR:-3} MKL_NUM_THREADS=${THR:-3} OPENBLAS_NUM_THREADS=${THR:-3}
jl=()
for n in "$@"; do
  if [ $MODE = layers ]; then
    dir=${n%%:*}; pre=${n#*:}; i=0
    for L in $($PY -c "import json,sys; print(' '.join(map(str, json.load(open(sys.argv[1]))['layers'])))" $D/l0/$dir/info.json); do
      jl+=("$dir $i ${pre}_L$L"); i=$((i + 1)); done
  else
    # raw OWL readouts get tag owlraw_* so they never collide with the raw tokenizer variant's raw_last / raw_mean
    case $n in raw_*) jl+=("$n 0 owl${n}");; *) jl+=("$n 0 ${n}_last" "$n 1 ${n}_mean");; esac
  fi
done
printf '%s\n' "${jl[@]}" | xargs -P ${PAR:-5} -L 1 bash -c '
  nice -n 10 '"$PY"' '"$E"'/code/probe/probe.py --cases '"$E"'/probe/cases.npz --labels '"$E"'/labels --owl-scores '"$E"'/owl/probe_scores.csv \
    --kid '"$D"'/l0/$0/kid.npy --vert '"$D"'/l0/$0/vert.npy --feat-ids '"$D"'/l0/$0/ids.npy --layer $1 --protocol sub \
    --pca 256 --tag $2 --out '"$O"' > '"$O"'/$2.stdout 2>&1; echo "[probe] $2 rc $?"'
$PY $E/code/probe/summarize.py $O | tee $D/summary.md
