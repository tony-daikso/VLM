#!/bin/bash
# CT-rate: step-(c) probes, one per LLM layer (sub protocol, PCA 256 as (b))
set -e
W=/media/daikso/Tony/VLM/OWL/report_gen/m4/probe_tokens/P_gt
BK=/media/daikso/Tony/A6000/Tony_backup_20261116/Tony/VLM/OWL
PY=/home/daikso/miniconda3/envs/radar/bin/python
L=/media/daikso/Tony/VLM/OWL/report_gen/m4/probe_tokens/labels
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
cd $W/code
nice -n 10 $PY -c "
import numpy as np
h = np.load('$W/hs_c/hs.npy', mmap_mode='r')
np.save('$W/hs_c/kid.npy', np.ascontiguousarray(h[:, :2])); np.save('$W/hs_c/vert.npy', np.ascontiguousarray(h[:, 2:]))
print(h.shape, np.isfinite(h[:64].astype(np.float32)).all())"
for i in 0 1 2 3 4; do
  LY=$(echo "0 8 14 20 27" | cut -d" " -f$((i+1)))
  nice -n 10 $PY probe.py --cases $W/work/cases.npz --labels $L --owl-scores $BK/report_gen/m4/improve/probe/probe_scores.csv \
    --kid $W/hs_c/kid.npy --vert $W/hs_c/vert.npy --feat-ids $W/hs_c/ids.npy --layer $i --protocol sub --pca 256 --tag c_L$LY --out $W/results
done
echo ALLDONE
