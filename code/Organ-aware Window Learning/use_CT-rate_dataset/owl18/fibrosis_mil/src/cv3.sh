PY=/work/james128333/Tony/envs/ctft/bin/python; S=/work/james128333/Tony/fibrosis_mil/src/fm_train.py
$PY $S --mode cv --cfg c1 --epochs 12 --n_train 128 --lr 1e-4
$PY $S --mode cv --cfg c2 --epochs 20 --n_train 192 --lr 1e-4
$PY $S --mode cv --cfg c3 --epochs 12 --n_train 128 --lr 3e-4 --lr_head 2e-3
