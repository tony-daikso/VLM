#!/bin/bash
# Spark CPU, nice 10: piecewise-normalised patches + instance flags for all 23,868 cohort rows (Spark-host ids first = pilot).
cd ~/Desktop/Tony/mosaic_5mm/I2_MILv2
PY=~/Desktop/Tony/radar_env/bin/python
OMP_NUM_THREADS=1 nice -n 10 $PY -W ignore src/i2_extract.py work/ids_spark.txt 8 > logs/extract_spark.out 2>&1
F_FROMCT=1 OMP_NUM_THREADS=1 nice -n 10 $PY -W ignore src/i2_extract.py work/ids_ct.txt 8 > logs/extract_ct.out 2>&1
touch work/EXTRACT_DONE
