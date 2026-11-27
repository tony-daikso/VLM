#!/bin/bash
# after drive_i_spark: put coords + meta (no bag arrays) on CT-rate I_mil/bags/ for the eval agent
set -u
I=~/Desktop/Tony/hiatal_hernia_5mm/I_mil; CTH=daikso@192.168.0.189; CTI=/media/daikso/Tony/CT-rate/owl18/hiatal_hernia_5mm/I_mil
cd $I
until [ -f logs/DRIVE_I_SPARK_DONE ] || [ -f logs/MASTER_DEAD ]; do sleep 60; done
[ -f work/bags_meta.csv ] || { echo "no merged meta"; exit 1; }
ssh $CTH "mkdir -p $CTI/bags && cp $CTI/work/bags_ct/coords_ct.npy $CTI/work/bags_ct/bags_meta_ct.csv $CTI/bags/" && \
rsync -a work/bags_spark/coords_spark.npy work/bags_spark/bags_meta_spark.csv work/bags_meta.csv work/coord_cols.txt work/bags_stats.txt bag_design.txt $CTH:$CTI/bags/ && \
echo "[$(date "+%F %T")] coords+meta on CT-rate bags/" && touch logs/POST_COORDS_DONE
