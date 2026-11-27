# full train 5-fold CV with the pilot-selected config (CFG / TASKS set in the env file src/full_cfg.env), then final + dev once
cd /work/u3254574/Tony/bronchiectasis_mil5
source src/full_cfg.env
$PY src/bx_train.py --mode cv --cfg full_$CFG --tasks $TASKS --index work/index_full.csv --gpu_resident 0 --io_threads 10 || exit 1
$PY src/bx_train.py --mode final --cfg full_$CFG --tasks $TASKS --index work/index_full.csv --dev_index work/index_dev.csv --gpu_resident 0 --io_threads 10
