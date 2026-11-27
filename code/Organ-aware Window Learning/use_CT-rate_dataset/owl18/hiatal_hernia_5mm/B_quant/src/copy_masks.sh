#!/bin/bash
# copy 5 mm TS masks CT-rate all5mm/features/masks -> masks5 in on-disk (inode) order, 500 per batch via staging dir (atomic mv)
cd ~/Desktop/Tony/hiatal_hernia_5mm/B_quant
mkdir -p masks5_stage
ls masks5 | sort > lists/_have_now.txt
sort lists/mask_files.txt | comm -23 - lists/_have_now.txt > lists/_need.txt
awk 'NR==FNR{n[$1]=1;next} ($1 in n)' lists/_need.txt lists/masks_inode_order_all.txt > lists/need_inode.txt
echo "need $(wc -l < lists/need_inode.txt)"
rm -f lists/nb_*; split -l 500 lists/need_inode.txt lists/nb_
for f in lists/nb_*; do
  ssh daikso@192.168.0.189 "cd /media/daikso/Tony/CT-rate/owl18/all5mm/features/masks && tar cf - -T -" < $f | tar xf - -C masks5_stage && mv masks5_stage/*.nii.gz masks5/
  echo "$(date +%T) $f $(ls masks5 | wc -l)"
done
echo COPY_DONE
