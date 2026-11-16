#!/bin/bash
# (11-07, after the A6000 reboot) replaces mac_push_nc.sh: the Mac copy of nifti_3mm_nc is gone, so the A6000 pulls the
# rolling NIfTI window for a6_nc15.sh straight from the CT-rate ext4 copy. Keeps <= WIN files of not-yet-done ids in
# data/nc/nifti15. Ends when nc15.log has NC15_DONE.
B=~/Desktop/Tony/VLM/OWL/cg10k_nc; CT=daikso@192.168.0.189; SRC=/media/daikso/Tony/VLM/data/CT/CG/10000_data/nifti_3mm_nc
D=$B/data/nc; WIN=${WIN:-400}; T=$(mktemp -d)
while ! grep -q NC15_DONE $B/nc15.log; do
  if [ -n "$LIST" ]; then comm -12 <(sort $LIST) <(sort $D/todo.txt) > $T/todo; else sort $D/todo.txt > $T/todo 2>/dev/null; fi; ls $D/nifti15 | grep "nii.gz$" | sed "s/.nii.gz//" | sort > $T/have
  n=$((WIN - $(comm -12 $T/todo $T/have | wc -l)))
  if [ $n -gt 50 ]; then
    comm -23 $T/todo $T/have | head -n $n | sed "s/$/.nii.gz/" > $T/push
    [ -s $T/push ] && rsync -a --files-from=$T/push $CT:$SRC/ $D/nifti15/ && echo "$(date +%T) pulled $(wc -l < $T/push)"
  fi
  sleep 30
done; rm -rf $T; echo "$(date +%T) PULL_DONE"
