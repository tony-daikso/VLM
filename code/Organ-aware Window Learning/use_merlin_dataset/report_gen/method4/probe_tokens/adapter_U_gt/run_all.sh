#!/bin/bash
# probe_tokens / adapter_U_gt full run on CT-rate (3080 + CPU): extract -> reduce (GPU PCA) -> fit (sklearn, 6 jobs)
set -euo pipefail
D=/media/daikso/Tony/VLM/OWL/report_gen/m4/probe_tokens/adapter_U_gt
P=$HOME/miniconda3/envs/radar/bin/python
cd $D/code
echo "[$(date '+%m-%d %H:%M:%S')] start" 
[ -f ../out/extract_info.json ] || nice -n 10 ionice -c2 -n7 $P extract_adapter.py --out ../out --batch 32 --workers 3
echo "[$(date '+%m-%d %H:%M:%S')] extract done"
nice -n 10 ionice -c2 -n7 $P fit_probe.py reduce --feat ../out
echo "[$(date '+%m-%d %H:%M:%S')] reduce done"
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 nice -n 10 $P fit_probe.py fit --feat ../out --jobs 6
echo "[$(date '+%m-%d %H:%M:%S')] fit done"
