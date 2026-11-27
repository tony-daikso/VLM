#!/bin/bash
# pilot chain (CT-rate): (bench done separately, per-file IO) -> balanced pilot cv -> no-balance ablation cv -> eval.  Each GPU step queues on an idle 3080.
B=/media/daikso/Tony/CT-rate/owl18/emphysema_balmil5; PY=/home/daikso/miniconda3/envs/radar/bin/python; cd $B
src/e_run.sh cv pilot_spark --hosts spark || exit 1
src/e_run.sh cv pilot_spark_nobal --hosts spark --no_balance 1 || exit 1
nice -n 10 $PY -W ignore src/e_eval.py pilot_spark --hosts_spark > logs/eval_pilot_spark.out 2>&1
nice -n 10 $PY -W ignore src/e_eval.py pilot_spark_nobal --hosts_spark > logs/eval_pilot_spark_nobal.out 2>&1
echo "$(date '+%F %T') pilot chain done" >> logs/queue.log
