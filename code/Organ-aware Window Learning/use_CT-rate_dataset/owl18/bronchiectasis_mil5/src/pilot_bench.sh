cd /work/u3254574/Tony/bronchiectasis_mil5
$PY src/bx_train.py --mode bench --cfg bench --index work/index_bench.csv --max_cases 800 --gpu_resident 1 --bench_steps 60
$PY src/bx_train.py --mode bench --cfg bench_cpu --index work/index_bench.csv --max_cases 800 --gpu_resident 0 --bench_steps 60
