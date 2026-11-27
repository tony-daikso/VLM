# step 3 (OPTIONAL on nano5b; default plan runs it free on the CT-rate 3080) = cell 3: fib5 full_c1_5mm fold<k>.pt on thin,
# plus re-prediction at 5 mm (reproduction check vs fib5 oof.csv). Needs $W/xinfer_src/full_c1_5mm/fold{0..4}.pt.
source $W/sbatch/common.sh
$PY $W/src/fx_train.py $ARGS --mode xinfer --cfg xinfer_5mm_c1 --xinfer_run $W/xinfer_src/full_c1_5mm --xres thin,5mm
