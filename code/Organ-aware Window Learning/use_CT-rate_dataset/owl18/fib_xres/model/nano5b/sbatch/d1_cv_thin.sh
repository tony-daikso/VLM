# step 1 = thin MIL 5-fold CV (cells 1, 2): train on thin (RAM), OOF of every fold at thin AND 5 mm (5 mm read from disk).
source $W/sbatch/common.sh
$PY $W/src/fx_train.py $ARGS --mode cv --cfg thin_c1 --res thin --ram thin
