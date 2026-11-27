#!/bin/bash
cd /home/daikso_spark/Desktop/Tony/pbt_wall5_measure
export OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=
LIST=${1:-lists/ids_feed_train.txt}
nohup nice -n 10 /home/daikso_spark/Desktop/Tony/radar_env/bin/python src/fetch5.py --stage $PWD/stage --ids $LIST --qc-ids lists/ids_qc50.txt --skip-dirs $PWD/work/feat --threads 5 --max-ready 24 >> logs/fetch5.log 2>&1 < /dev/null &
echo $! > logs/fetch5.pid
