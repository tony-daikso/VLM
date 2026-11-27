# 1-GPU benchmark: 3,000 cases preloaded to RAM, 100 train steps + 256-bag predict; prints img/s (cfg bench, not used for results)
$PY /work/u3254574/Tony/fib5/src/fib5_train.py --root /work/u3254574/Tony/fib5 --mode bench --cfg bench --ram 1 --max_cases 3000 --bench_steps 100 --io_threads 12
