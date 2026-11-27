#!/bin/bash
# pull CT-rate-extracted patches+meta to Spark as one inode-ordered tar stream (HDD-friendly); only files missing on Spark
D=$HOME/Desktop/Tony/fib5; C=/media/daikso/Tony/CT-rate/owl18/fib5/work; H=daikso@192.168.0.189
until ssh -o BatchMode=yes $H test -e /media/daikso/Tony/CT-rate/owl18/fib5/logs/CTRATE_ALL_DONE; do sleep 30; done
scp -q $H:$C/ids_ctrate.txt $H:$C/ids_ctrate_nii.txt $D/work/
cat $D/work/ids_ctrate.txt $D/work/ids_ctrate_nii.txt | while read v; do if [ -e $D/work/patches/$v.npy ] && [ -e $D/work/meta/$v.npz ]; then :; else echo $v; fi; done > $D/work/pull_list.txt
echo "to pull: $(wc -l < $D/work/pull_list.txt) $(date)" >> $D/logs/pull_tar.log
scp -q $D/work/pull_list.txt $H:$C/pull_list_spark.txt
scp -q $D/src/tar_sender.sh $H:/media/daikso/Tony/CT-rate/owl18/fib5/src/tar_sender.sh
ssh -o BatchMode=yes $H bash /media/daikso/Tony/CT-rate/owl18/fib5/src/tar_sender.sh | tar xf - -C $D/work/
echo "PULL_DONE rc=$? $(date) patches=$(ls $D/work/patches | wc -l) meta=$(ls $D/work/meta | wc -l)" >> $D/logs/pull_tar.log
