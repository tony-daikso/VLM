#!/bin/bash
# U5 opt6 heads on the all5mm features. Run from the Mac relay (ssh aliases CT-rate, sparks); nothing is stored on the Mac.
#   1) CT-rate CPU: train/dev RADAR subset of radar5.h5 + OWL cache from owl5/emb (opt6_u5.py matrix)
#   2) relay -> Spark (md5 checked)   3) Spark GB10: RADAR queue (9 nodule heads) + OWL queue (8 mt *_age, mt6_rules,
#      fs_meanr2_w0) + ens8_mt_age   4) out5mm (scores + model_full.pt / model_folds.pt + logs) -> CT-rate U5_opt6/out5mm/
# usage: bash run5mm.sh            (env overrides: RADAR5, EMB5, LANES)
set -eu
O=/media/daikso/Tony/CT-rate/owl18/all5mm
U=$O/heads/U5_opt6
SP=/home/daikso_spark/Desktop/Tony/all5mm/heads/U5_opt6
RADAR5=${RADAR5:-$O/features/radar5.h5}
ssh CT-rate "test -f $RADAR5" || RADAR5=$O/features/radar5/ctrate_radar5.h5
EMB5=${EMB5:-$O/features/owl5/emb}
LANES=${LANES:-3}
PYC='~/miniconda3/envs/radar/bin/python'
BK=/media/daikso/Tony/A6000/Tony_backup_20261116/Tony/VLM/ctrate_owl18
ssh CT-rate "test -f $RADAR5 && test -d $EMB5" || { echo "5mm features not there: $RADAR5 / $EMB5"; exit 2; }
# 1) CT-rate: RADAR subset + OWL cache (rows lacking any OWL window are dropped -> split_traindev_owl.csv, used by ALL heads)
ssh CT-rate "mkdir -p $U/data5mm && cp $O/lists/split_traindev.csv $U/data5mm/split_traindev.csv && cd $U && \
  OMP_NUM_THREADS=4 nice $PYC src/opt6_u5.py --split data5mm/split_traindev.csv --owl_emb_dir $EMB5 --emb_matrix data5mm/emb_matrix_5mm.npz matrix > logs/5mm_matrix.log 2>&1; \
  SPL=data5mm/split_traindev.csv; [ -f data5mm/split_traindev_owl.csv ] && SPL=data5mm/split_traindev_owl.csv; cp \$SPL data5mm/split_used.csv; \
  nice $PYC src/prep_data.py --split data5mm/split_used.csv --radar_h5 $RADAR5 --out data5mm > logs/5mm_radar_subset.log 2>&1; \
  cp $BK/opt6/data/opt6_aux_traindev.csv data/labels_traindev.csv data5mm/ ; tail -3 logs/5mm_matrix.log logs/5mm_radar_subset.log"
# 2) relay to Spark
ssh sparks "mkdir -p $SP/data5mm $SP/out5mm"
for f in emb_matrix_5mm.npz radar_traindev.h5 split_used.csv labels_traindev.csv opt6_aux_traindev.csv; do
  ssh CT-rate "cat $U/data5mm/$f" | ssh sparks "cat > $SP/data5mm/$f.part && mv $SP/data5mm/$f.part $SP/data5mm/$f"
  [ "$(ssh CT-rate "md5sum < $U/data5mm/$f")" = "$(ssh sparks "md5sum < $SP/data5mm/$f")" ] || { echo "MD5_MISMATCH $f"; exit 1; }
done
# 3) Spark GB10 (RADAR and OWL queues in parallel; ens8_mt_age after the OWL queue)
ssh sparks "cd $SP && D=$SP/data5mm && export PY=\$HOME/Desktop/Tony/radar_env/bin/python EMB=\$D/emb_matrix_5mm.npz RADAR=\$D/radar_traindev.h5 \
  SPLIT=\$D/split_used.csv LABELS=\$D/labels_traindev.csv AUX=\$D/opt6_aux_traindev.csv && \
  N0=\$(grep -c 'QUEUE_DONE src/queue_.*out5mm' logs/queue.log 2>/dev/null || true); \
  (nohup src/runq.sh src/queue_radar.txt $LANES out5mm > logs/runq_radar_5mm.out 2>&1 < /dev/null &) ; \
  (nohup src/runq.sh src/queue_owl.txt $LANES out5mm ens > logs/runq_owl_5mm.out 2>&1 < /dev/null &) ; \
  while [ \$(grep -c 'QUEUE_DONE src/queue_.*out5mm' logs/queue.log) -lt \$((\${N0:-0} + 2)) ]; do sleep 30; done; grep -h ' DONE \|Traceback' logs/out5mm_*.log | cut -c1-160"
# 4) back to CT-rate
ssh sparks "cd $SP && tar cf - out5mm logs" | ssh CT-rate "cd $U && tar xf - && ls out5mm | wc -l"
echo RUN5MM_DONE
