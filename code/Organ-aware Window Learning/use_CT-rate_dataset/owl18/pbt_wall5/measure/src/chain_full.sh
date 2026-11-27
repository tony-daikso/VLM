#!/bin/bash
# Spark-side chain (no Mac needed): when the train feed is finished, copy all 5 mm feature JSONs to CT-rate and run
# eval5.py (-> tables/full_train/, figs/full_train/) and run_compare5.sh same5mm_train on CT-rate.
cd /home/daikso_spark/Desktop/Tony/pbt_wall5_measure
C=daikso@192.168.0.189
M=/media/daikso/Tony/CT-rate/owl18/pbt_wall5/measure
while true; do
  if [ -f stage/FEED_DONE ] && [ "$(ls stage | grep -c '^READY_')" = 0 ] && ! pgrep -f "src/run5_crop.py --stage" > /dev/null; then break; fi
  # run5_crop exits by itself once FEED_DONE exists and nothing is ready
  sleep 120
done
echo "$(date '+%F %T') feed + measure finished: $(ls work/feat | wc -l) feats" >> logs/chain_full.log
tar cf - work/feat work/xs work/feat_thinvs work/feat_img5 work/feat_seg5 work/xs_thinvs work/xs_img5 work/xs_seg5 logs/run5_crop.csv logs/fetch5.log \
  | ssh -o BatchMode=yes $C "cd $M && mkdir -p spark_logs && tar xf - --transform 's#^logs/#spark_logs/#'" >> logs/chain_full.log 2>&1
echo "$(date '+%F %T') synced to CT-rate rc=$?" >> logs/chain_full.log
ssh -o BatchMode=yes $C "cd $M && export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 CUDA_VISIBLE_DEVICES= && OUTSUB=full_train/ NBOOT=1000 nice -n 10 /home/daikso/miniconda3/envs/radar/bin/python -W ignore src/eval5.py > logs/eval5_full_train.log 2>&1; compare/run_compare5.sh same5mm_train > logs/compare_full_train.out 2>&1; echo \$(date '+%F %T') chain done >> logs/notes.txt" >> logs/chain_full.log 2>&1
echo "$(date '+%F %T') CT-rate eval + compare finished rc=$?" >> logs/chain_full.log
