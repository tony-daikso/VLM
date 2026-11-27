#!/bin/bash
# J1 seeds queue (Spark GB10): seeds 3,4,5 of I2 fV1 recipe (cv then final), serial, one job at a time.
# Waits for any other *train.py GPU job (fibrosis fb_train, J2, ...) to finish before each step; never touches root vLLM.
J=~/Desktop/Tony/mosaic_5mm/J1_seeds; PY=~/Desktop/Tony/radar_env/bin/python; cd $J
for S in 3 4 5; do for MODE in cv final; do
  CFG=fV1s$S
  [ -f logs/STOP_queue ] && { echo "$(date +%F_%T) STOP" >> logs/queue.log; exit 0; }
  [ $MODE = cv ] && [ -f runs/$CFG/cv.done ] && continue
  [ $MODE = final ] && [ -f runs/$CFG/final.done ] && continue
  while pgrep -f "train.py" | grep -v $$ | xargs -r ps -o pid=,cmd= -p 2>/dev/null | grep -v pgrep | grep -q python; do sleep 60; done
  echo "$(date +%F_%T) start $CFG $MODE" >> logs/queue.log
  OMP_NUM_THREADS=4 nice -n 5 $PY -W ignore src/i2_train.py --cfg $CFG --mode $MODE --hosts spark,ct --draws 11000 --seed $S > logs/train_${CFG}_${MODE}.out 2>&1
  RC=$?; echo "$(date +%F_%T) end $CFG $MODE rc=$RC" >> logs/queue.log
  [ $RC = 0 ] || exit $RC
done; done
echo "$(date +%F_%T) all done" >> logs/queue.log
