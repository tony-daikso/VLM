#!/bin/bash
# J2 GPU queue (Spark GB10, one job at a time, J1 has priority).
# runs/QUEUE lines: "<cfg> <mode> <args...>"; a line is consumed when it starts.  cv runs one fold per invocation; before every fold
# the queue waits while ANY non-root, non-J2 process holds a GPU context (J1 / other agents; root vLLM is ignored), and after every
# fold it pauses 120 s; it also waits while J1_seeds/src/j1_queue.sh is alive (J1 priority, SPARK_GPU_QUEUE.txt) and so a polling J1 launcher can take the GPU first.
cd ~/Desktop/Tony/mosaic_5mm/J2_contrast
PY=~/Desktop/Tony/radar_env/bin/python
others() {
  for pid in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null); do
    u=$(ps -o user= -p $pid 2>/dev/null); c=$(tr '\0' ' ' < /proc/$pid/cmdline 2>/dev/null)
    [ -z "$u" ] && continue; [ "$u" = "root" ] && continue
    [[ "$c" == *J2_contrast* ]] && continue
    echo $pid
  done
}
waitfree() { while [ -n "$(others)" ] || pgrep -f j1_queue.sh > /dev/null || [ ! -f logs/extract_ids_spark_spark.done ]; do echo "$(date +%F_%T) wait GPU busy: $(others | tr '\n' ' ')" >> logs/queue_wait.log; sleep 120; done; }
while true; do
  [ -f logs/STOP_queue ] && exit 0
  L=$(head -1 runs/QUEUE 2>/dev/null)
  if [ -z "$L" ]; then sleep 60; continue; fi
  sed -i 1d runs/QUEUE
  CFG=$(echo $L | awk '{print $1}'); MODE=$(echo $L | awk '{print $2}'); ARGS=$(echo $L | cut -d" " -f3-)
  if [ "$MODE" = "cv" ]; then
    for k in 0 1 2 3 4; do
      [ -f runs/$CFG/oof_fold$k.csv ] && continue
      [ -f logs/STOP_queue ] && exit 0
      waitfree
      echo "$(date +%F_%T) start $CFG cv fold$k $ARGS" >> logs/queue.log
      OMP_NUM_THREADS=4 nice -n 5 $PY -W ignore src/j2_train.py --cfg $CFG --mode cv --folds $k $ARGS >> logs/train_${CFG}_cv.out 2>&1
      echo "$(date +%F_%T) end $CFG cv fold$k exit $?" >> logs/queue.log
      sleep 120
    done
  else
    waitfree
    echo "$(date +%F_%T) start $CFG $MODE $ARGS" >> logs/queue.log
    OMP_NUM_THREADS=4 nice -n 5 $PY -W ignore src/j2_train.py --cfg $CFG --mode $MODE $ARGS >> logs/train_${CFG}_${MODE}.out 2>&1
    echo "$(date +%F_%T) end $CFG $MODE exit $?" >> logs/queue.log
    sleep 120
  fi
done
