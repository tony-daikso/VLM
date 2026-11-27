# only if the pilot FAILS (then the pilot final model is the last stage): train on all pilot cases, predict dev once
cd /work/u3254574/Tony/bronchiectasis_mil5
CFG=${CFG:?}; TASKS=${TASKS:?}
$PY src/bx_train.py --mode final --cfg $CFG --tasks $TASKS --index work/index_pilot.csv --dev_index work/index_dev.csv --gpu_resident 1
