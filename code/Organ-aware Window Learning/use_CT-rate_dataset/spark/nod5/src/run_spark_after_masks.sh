#!/bin/bash
# waits for the masks5 pull to finish (rc=0), checks count, then builds the Spark half of ft_cache5
cd ~/Desktop/Tony/nod5
until grep -q "^rc=" logs/masks5_pull.log; do sleep 30; done
grep -q "^rc=0" logs/masks5_pull.log || { echo "mask pull failed"; exit 1; }
n=$(ls masks5 | wc -l); echo "masks5: $n files"
[ "$n" -eq 13168 ] || { echo "mask count mismatch"; exit 1; }
exec nice -n 10 ~/Desktop/Tony/radar_env/bin/python -B src/build_cache5.py --ids-file lists/ids_spark.txt --tag spark \
  --out ~/Desktop/Tony/nod5/ft_cache5 --vol5 ~/Desktop/Tony/all5mm/vol5 --masks ~/Desktop/Tony/nod5/masks5 \
  --a5-src ~/Desktop/Tony/all5mm/src --split ~/Desktop/Tony/all5mm/lists/split_traindev.csv --workers 8
