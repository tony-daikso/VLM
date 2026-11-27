#!/bin/bash
# Arm Y2 phase A, CPU step on Spark: probe.py (unchanged, sub protocol, PCA 256) on the L0 readouts written by
# code_Y2/l0_extract.py, copied to <E>/probe/Y2A/l0/<name>/. Readout index 0 = last token, 1 = mean (raw_*: 0).
# usage: bash probe_l0_spark.sh <name> [<name> ...]   (env PAR = parallel probes, default 4)
set -uo pipefail
E=${E:-$HOME/Desktop/Tony/VLM/OWL/report_gen/m4/token_route_eval}
PY=${PY:-$HOME/Desktop/Tony/radar_env/bin/python}
LABELS=${LABELS:-$HOME/Desktop/Tony/VLM/OWL/report_gen/m4/probe_tokens/labels}
OWL_SCORES=${OWL_SCORES:-$HOME/Desktop/Tony/VLM/OWL/report_gen/m4/probe_tokens/llm_U_gt/data/probe_scores.csv}
D=$E/probe/Y2A; O=$D/results; mkdir -p $O
export OMP_NUM_THREADS=5 MKL_NUM_THREADS=5 OPENBLAS_NUM_THREADS=5
jobs_list=()
for n in "$@"; do
  case $n in raw_*) R="0:owl$n";; *) R="0:${n}_last 1:${n}_mean";; esac
  for r in $R; do jobs_list+=("$n ${r%%:*} ${r#*:}"); done
done
printf '%s\n' "${jobs_list[@]}" | xargs -P ${PAR:-4} -L 1 bash -c '
  nice -n 10 '"$PY"' '"$E"'/code/probe/probe.py --cases '"$E"'/probe/cases.npz --labels '"$LABELS"' --owl-scores '"$OWL_SCORES"' \
    --kid '"$D"'/l0/$0/kid.npy --vert '"$D"'/l0/$0/vert.npy --feat-ids '"$D"'/l0/$0/ids.npy --layer $1 --protocol sub \
    --pca 256 --tag $2 --out '"$O"' > '"$O"'/$2.stdout 2>&1; echo "[probe] $2 rc $?"'
$PY $E/code/probe/summarize.py $O | tee $D/summary.md
