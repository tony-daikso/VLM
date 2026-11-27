#!/bin/bash
# r3x extras, parallel lanes (Spark CPU): one opt6_u5 mean_r head per call
cd ~/Desktop/Tony/fib5/r3x
PY=~/Desktop/Tony/radar_env/bin/python
D=~/Desktop/Tony/all5mm/heads/U5_opt6/data5mm
U5=~/Desktop/Tony/all5mm/heads/U5_opt6/src
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6
n=$1; lab=$2; [ -f "$lab" ] || lab=$PWD/extras/$lab
/usr/bin/time -f "%e s wall" nice -n 10 $PY src/r3x_opt6.py $U5 --split $D/split_used.csv --labels $lab --aux $D/opt6_aux_traindev.csv \
  --emb_matrix $D/emb_matrix_5mm.npz --radar_h5 $D/radar_traindev.h5 --out_dir $PWD/extras \
  head --name $n --tasks pulmonary_fibrotic_sequela --head mean_r --solver lbfgs --device cpu --lams 0.03,0.1,0.3,1,3 > logs/extra_$n.log 2>&1
echo "EXTRA_DONE $n $?" >> logs/extras_done_v2.txt
