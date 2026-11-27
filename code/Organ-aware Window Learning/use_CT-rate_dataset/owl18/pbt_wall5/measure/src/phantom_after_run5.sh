#!/bin/bash
# start the full 5 mm phantom (5 workers) once run5 has caught up with all available seg5 (keeps this host at <= 6 workers)
cd /home/daikso_spark/Desktop/Tony/pbt_wall5_measure
R=/home/daikso_spark/Desktop/Tony/airway_emb_5mm
while true; do
  avail=$(comm -12 <(ls $R/seg5 | sed "s/.b2$//" | sort) <(sort lists/ids_spark_prio.txt) | wc -l)
  have=$(ls work/feat | wc -l)
  [ "$have" -ge "$((avail - 3))" ] && break
  sleep 120
done
echo "$(date) run5 caught up ($have/$avail) -> phantom5" >> logs/phantom5.log
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=
nice -n 10 /home/daikso_spark/Desktop/Tony/radar_env/bin/python src/phantom5.py --workers 5 >> logs/phantom5.log 2>&1
echo "$(date) phantom5 exit $?" >> logs/phantom5.log
