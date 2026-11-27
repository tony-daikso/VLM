#!/bin/bash
# r3x extras on Spark CPU: fs3 mean_r heads (opt6_u5 mean_r, LBFGS, w0, std unit, 5 lobes) on fib3 labels
cd ~/Desktop/Tony/fib5/r3x
PY=~/Desktop/Tony/radar_env/bin/python
D=~/Desktop/Tony/all5mm/heads/U5_opt6/data5mm
U5=~/Desktop/Tony/all5mm/heads/U5_opt6/src
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6
for spec in "fs3ov_meanr_w0 labels_fs3ov.csv" "fs3mild_meanr_w0 labels_fs3mild.csv" "fs_meanr2_w0_cpucheck $D/labels_traindev.csv"; do
  set -- $spec; n=$1; lab=$2; [ -f "$lab" ] || lab=$PWD/extras/$lab
  /usr/bin/time -f "%e s wall" nice -n 10 $PY src/r3x_opt6.py $U5 --split $D/split_used.csv --labels $lab --aux $D/opt6_aux_traindev.csv \
    --emb_matrix $D/emb_matrix_5mm.npz --radar_h5 $D/radar_traindev.h5 --out_dir $PWD/extras \
    head --name $n --tasks pulmonary_fibrotic_sequela --head mean_r --solver lbfgs --device cpu --lams 0.03,0.1,0.3,1,3 > logs/extra_$n.log 2>&1
done
echo EXTRAS_DONE >> logs/extras_done_v2.txt
