#!/bin/bash
# I_mil Spark driver: wait for both bag runs -> pull CT-rate half to Spark staging -> merge meta -> push to nano5b (existing
# ControlMaster only; never opens a new login) -> verify sizes -> BAGS_READY -> delete staging -> copy meta back to CT-rate.
set -u
I=~/Desktop/Tony/hiatal_hernia_5mm/I_mil; P=~/Desktop/Tony/radar_env/bin/python
CTH=daikso@192.168.0.189; CTI=/media/daikso/Tony/CT-rate/owl18/hiatal_hernia_5mm/I_mil
NB=/work/u3254574/Tony/hiatal_hernia_5mm/I_mil/data
cd $I
say() { echo "[$(date '+%F %T')] $*"; }
mux() { ssh -O check nano5b >/dev/null 2>&1 || { say "nano5b ControlMaster NOT running -> stop (no login attempt)"; touch logs/MASTER_DEAD; exit 2; }; }
until [ -f work/bags_spark/DONE_bags_spark ] && ssh $CTH "test -f $CTI/work/bags_ct/DONE_bags_ct"; do sleep 120; done
say "both bag runs done: spark $(cat work/bags_spark/DONE_bags_spark) ct $(ssh $CTH cat $CTI/work/bags_ct/DONE_bags_ct)"
mkdir -p stage_ct
rsync -a --partial $CTH:$CTI/work/bags_ct/ stage_ct/ || { say "pull CT failed"; exit 1; }
say "pulled CT half: $(du -sh stage_ct | cut -f1)"
OMP_NUM_THREADS=2 nice -n 10 $P src/i_a_merge.py --parts "stage_ct|ct" "work/bags_spark|spark" \
  --split ~/Desktop/Tony/all5mm/lists/split_traindev.csv --master ~/Desktop/Tony/hiatal_hernia_5mm/C_cnn/work/master.csv \
  --out work > logs/merge.log 2>&1 || { say "merge failed"; exit 1; }
say "merged meta"
mux
ssh -o BatchMode=yes nano5b "mkdir -p $NB" || { say "mkdir failed"; exit 1; }
for f in work/bags_meta.csv work/coord_cols.txt work/bags_stats.txt bag_design.txt \
         work/bags_spark/bags_meta_spark.csv work/bags_spark/coords_spark.npy stage_ct/bags_meta_ct.csv stage_ct/coords_ct.npy \
         work/bags_spark/bags_spark.npy stage_ct/bags_ct.npy; do
  mux
  rsync -a --partial -e "ssh -o BatchMode=yes" $f nano5b:$NB/ || { say "push $f failed"; exit 1; }
  say "pushed $f"
done
mux
for f in bags_spark.npy bags_ct.npy coords_spark.npy coords_ct.npy bags_meta.csv; do
  src=$( [ -f work/$f ] && echo work/$f || ( [ -f work/bags_spark/$f ] && echo work/bags_spark/$f || echo stage_ct/$f ) )
  a=$(stat -c %s $src); b=$(ssh -o BatchMode=yes nano5b "stat -c %s $NB/$f")
  [ "$a" = "$b" ] || { say "size mismatch $f $a vs $b"; exit 1; }
done
say "sizes verified"
mux
ssh -o BatchMode=yes nano5b "date '+%F %T' > $NB/BAGS_READY; du -sh $NB" && say "BAGS_READY touched"
rm -rf stage_ct && say "Spark staging removed"
rsync -a work/bags_meta.csv work/coord_cols.txt work/bags_stats.txt logs/merge.log $CTH:$CTI/work/ && say "meta copied back to CT-rate"
touch logs/DRIVE_I_SPARK_DONE; say "all done"
