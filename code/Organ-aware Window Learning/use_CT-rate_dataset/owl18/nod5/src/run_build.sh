#!/bin/bash
# nod5 det5mm_ft: build driver on CT-rate (CPU host). Two resumable builders over the same list, opposite order:
#   CPU   : 8 workers, torch on CPU
#   3080  : 3 workers, matrix resampling on the local RTX 3080 (free local GPU on the CPU host; no paid GPU involved)
# Repeats every 10 min while C5 is still arriving (A's CT-rate half in nod5/ft_cache5, Spark half copied to det5mm_ft/c5_spark);
# cases without C5 meta are skipped and picked up next round. Exits when every id of the list is preprocessed (or 30 rounds).
# Stop: touch $FT/STOP (both builders honour it).
FT=/media/daikso/Tony/CT-rate/owl18/nod5/det5mm_ft
PY=~/miniconda3/envs/radar/bin/python
SRC=/media/daikso/Tony/CT-rate/owl18/nod5/src
LIST=${1:-$FT/lists/batch1_5k_ids.txt}
cd $FT
tac $LIST > $FT/lists/build_rev.txt
for round in $(seq 1 30); do
  [ -f $FT/STOP ] && break
  echo "[$(date '+%F %T')] round $round"
  NOD5_PP_DEVICE=cpu $PY $SRC/s2_build_c5.py --ids-file $LIST --workers 8 --tag b1cpu >> $FT/logs/build_cpu.log 2>&1 &
  P1=$!
  NOD5_PP_DEVICE=cuda $PY $SRC/s2_build_c5.py --ids-file $FT/lists/build_rev.txt --workers 3 --tag b1gpu >> $FT/logs/build_gpu.log 2>&1 &
  P2=$!
  wait $P1 $P2
  n=$(ls $FT/nnUNet_preprocessed/Dataset952_CTRATE5mmC5Nod/nnUNetPlans_3d_fullres | grep -c '_c5\.pkl$')
  echo "[$(date '+%F %T')] round $round finished: $n preprocessed cases"
  [ "$n" -ge "$(wc -l < $LIST)" ] && break
  sleep 600
done
echo "[$(date '+%F %T')] driver exit"
