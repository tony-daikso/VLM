#!/bin/bash
[ -f $HOME/Desktop/Tony/fib_xres/STOP_push ] && { echo "STOP_push present, no push"; exit 0; }
exec 9>$HOME/Desktop/Tony/fib_xres/push.lock; flock 9   # serialize pushes (two loops may overlap)
# fib_xres/model -> nano5b staging. Run from a host that reaches BOTH CT-rate and the nano5b relay (Spark: `bash push_to_nano5b.sh`;
# from the Mac replace SPARK_PREFIX). Streams tar (no large files on the relay). Resumable: only files not yet in sent_thin.txt.
# Data on the login node = file copy only (no compute). Never handles passwords; needs the nano5 ControlMaster already open.
set -e
CT=/media/daikso/Tony/CT-rate/owl18/fib_xres/model
DST=/work/u3254574/Tony/fib_xres
S="ssh -o BatchMode=yes -o ControlMaster=no -S $HOME/.ssh/cm-u3254574@nano5.nchc.org.tw:22 -o HostName=127.0.0.1 -o Port=9 nano5b"
# 1) code, lists, weights, sbatch (small)
ssh -o BatchMode=yes daikso@192.168.0.189 "tar cf - -C $CT src/fx_train.py lists/cohort_full.csv lists/ids_train_thin.txt weights -C $CT/nano5b sbatch" \
  | $S "mkdir -p $DST/data/patches_thin $DST/logs $DST/runs && tar xf - -C $DST"
ssh -o BatchMode=yes daikso@192.168.0.189 "test -f $CT/lists/ids_pair_ok.txt && tar cf - -C $CT lists/ids_pair_ok.txt || tar cf - -T /dev/null" | $S "tar xf - -C $DST"
# 2) thin patches (~112 GB when complete), only those not sent yet, inode order
ssh -o BatchMode=yes daikso@192.168.0.189 "cd $CT/work && touch ../logs/sent_thin.txt && ls patches_thin | grep -E '^train_.*\.npy$' | sort > ../logs/have_thin.txt \
  && comm -23 ../logs/have_thin.txt <(sort ../logs/sent_thin.txt) > ../logs/todo_thin.txt && wc -l < ../logs/todo_thin.txt"
ssh -o BatchMode=yes daikso@192.168.0.189 "cd $CT/work/patches_thin && sed 's/^/.\//' ../../logs/todo_thin.txt | xargs -r ls -i | sort -n | awk '{print \$2}' | tar cf - -T -" \
  | $S "tar xf - -C $DST/data/patches_thin"
ssh -o BatchMode=yes daikso@192.168.0.189 "cat $CT/logs/todo_thin.txt >> $CT/logs/sent_thin.txt"
$S "ls $DST/data/patches_thin | wc -l; du -sh $DST/data/patches_thin; ls /work/u3254574/Tony/fib5/work/patches | wc -l"
# 3) (only if d3 is run on nano5b) fib5 5 mm fold models for cell 3:
# ssh -o BatchMode=yes daikso@192.168.0.189 "tar cf - -C /media/daikso/Tony/CT-rate/owl18/fib5/runs full_c1_5mm/fold0.pt full_c1_5mm/fold1.pt full_c1_5mm/fold2.pt full_c1_5mm/fold3.pt full_c1_5mm/fold4.pt" | $S "mkdir -p $DST/xinfer_src && tar xf - -C $DST/xinfer_src"
