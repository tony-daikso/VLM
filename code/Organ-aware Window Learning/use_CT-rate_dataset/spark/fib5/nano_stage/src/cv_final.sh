# cv then final in one job (saves one data load + queue wait); final runs only if cv completed
$PY /work/u3254574/Tony/fib5/src/fib5_train.py --root /work/u3254574/Tony/fib5 --mode cv --cfg full_c1_5mm --ram 1 --io_threads 12 && \
[ -e /work/u3254574/Tony/fib5/runs/full_c1_5mm/cv.done ] && \
$PY /work/u3254574/Tony/fib5/src/fib5_train.py --root /work/u3254574/Tony/fib5 --mode final --cfg full_c1_5mm --ram 1 --io_threads 12
