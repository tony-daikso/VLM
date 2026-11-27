#!/bin/bash
# GPU queue (Spark GB10, one job at a time): each line of runs/QUEUE = "<cfg> <args...>"; a line is consumed when it starts.
cd ~/Desktop/Tony/mosaic_5mm/I2_MILv2
PY=~/Desktop/Tony/radar_env/bin/python
while true; do
  [ -f logs/STOP_queue ] && exit 0
  L=$(head -1 runs/QUEUE 2>/dev/null)
  if [ -z "$L" ]; then sleep 60; continue; fi
  sed -i 1d runs/QUEUE
  CFG=$(echo $L | awk '{print $1}'); ARGS=$(echo $L | cut -d" " -f2-)
  while [[ "$ARGS" == *"--patches pw"* || "$ARGS" == *"--excl"* ]] && [ ! -f logs/extract_ids_spark_spark.done ] && [ ! -f work/EXTRACT_DONE ]; do sleep 60; done
  if [[ "$ARGS" == *"--hosts spark,ct"* ]]; then while [ ! -f work/EXTRACT_DONE ]; do sleep 60; done; fi
  echo "$(date +%F_%T) start $CFG $ARGS" >> logs/queue.log
  OMP_NUM_THREADS=4 nice -n 5 $PY -W ignore src/i2_train.py --cfg $CFG $ARGS > logs/train_${CFG}.out 2>&1
  echo "$(date +%F_%T) end $CFG exit $?" >> logs/queue.log
done
