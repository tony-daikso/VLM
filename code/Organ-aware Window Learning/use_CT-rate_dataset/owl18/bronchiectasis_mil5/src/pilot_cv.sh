cd /work/u3254574/Tony/bronchiectasis_mil5
$PY src/bx_train.py --mode cv --cfg c1 --tasks y_bx,y_pbt --index work/index_pilot.csv --gpu_resident 1 || exit 1
$PY src/bx_train.py --mode cv --cfg c2 --tasks y_bx --index work/index_pilot.csv --gpu_resident 1
