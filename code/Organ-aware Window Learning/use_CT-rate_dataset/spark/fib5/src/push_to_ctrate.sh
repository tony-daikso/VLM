#!/bin/bash
# wait for the Spark extraction to finish, then copy patches+meta to CT-rate fib5/work (training data for the 3080)
D=$HOME/Desktop/Tony/fib5
until [ -e $D/logs/extract_spark-6736_ids_spark.done ]; do sleep 20; done
rsync -a $D/work/patches/ daikso@192.168.0.189:/media/daikso/Tony/CT-rate/owl18/fib5/work/patches/ && rsync -a $D/work/meta/ daikso@192.168.0.189:/media/daikso/Tony/CT-rate/owl18/fib5/work/meta/ && echo PUSH_DONE $(date) >> $D/logs/push_to_ctrate.log || echo PUSH_FAIL $(date) >> $D/logs/push_to_ctrate.log
