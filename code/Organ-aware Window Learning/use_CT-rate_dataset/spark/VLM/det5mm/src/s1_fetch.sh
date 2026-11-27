#!/bin/bash
# det5mm step 1: pull ft_cache C + meta for lists/batch1_5k_ids.txt from CT-rate (read only there). Resumable (rsync).
D=~/Desktop/Tony/VLM/det5mm; cd $D
SRC=daikso@192.168.0.189:/media/daikso/Tony/CT-rate/owl18/ft_cache
L=${1:-lists/batch1_5k_ids.txt}
t0=$(date +%s); echo "start $(date '+%F %T')" > logs/s1_fetch.time
sed 's/$/.b2/' $L > logs/s1_files_C.txt; sed 's/$/.json/' $L > logs/s1_files_meta.txt
rsync -a --files-from=logs/s1_files_meta.txt $SRC/meta/ cache/meta/ || exit 1
rsync -a --files-from=logs/s1_files_C.txt $SRC/C/ cache/C/ || exit 1
nC=$(ls cache/C | grep -c '\.b2$'); nM=$(ls cache/meta | grep -c '\.json$'); n=$(wc -l < $L)
echo "end $(date '+%F %T') seconds $(( $(date +%s) - t0 )) ids $n C $nC meta $nM du_C $(du -sh cache/C | cut -f1) du_meta $(du -sh cache/meta | cut -f1)" >> logs/s1_fetch.time
[ "$nC" -ge "$n" ] && [ "$nM" -ge "$n" ] && touch logs/S1_DONE
