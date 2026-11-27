#!/bin/bash
# pbt_wall5 seg progress:  ssh CT-rate bash /media/daikso/Tony/CT-rate/owl18/pbt_wall5/seg/src/progress.sh
A=/media/daikso/Tony/CT-rate/owl18/pbt_wall5/seg
cd $A
N=$(grep -c . lists/todo_5mm.txt)
ns=$(find stage -maxdepth 1 -name 'train_*.npz' ! -name '*.tmp.npz' | wc -l)
ne=$(find emb -maxdepth 1 -name 'train_*.npz' ! -name '*.tmp.npz' | wc -l)
nm=$(find masks -maxdepth 1 -name 'train_*.b2' | wc -l)
echo "$(date '+%F %T')  todo $N (+3,567 reused from airway_emb_5mm)  stage $ns  emb $ne  masks $nm  STOP=$([ -f STOP ] && echo yes || echo no)"
echo "prep : $(grep -E '^\[.*(s/case|finished)' logs/prep.log 2>/dev/null | tail -1)"
echo "gpu  : $(tail -1 logs/gpu_queue.log 2>/dev/null)"
echo "ext  : $(grep -E 's/case|finished' logs/extract_g3080.log 2>/dev/null | tail -1)"
[ -f logs/log_g3080.csv ] && awk -F, 'NR>1{g+=$4;p+=$6;n++} END{if(n) printf "ext  : %d cases, mean gpu_s %.2f pool_s %.2f\n", n, g/n, p/n}' logs/log_g3080.csv
[ -f logs/gpu_3080.csv ] && tail -20 logs/gpu_3080.csv | awk -F', ' '{u+=$2;m+=$3;n++} END{if(n) printf "3080 : last 10 min util %.0f%%, mem %.0f MiB\n", u/n, m/n}'
nf=$(cat logs/failed_g3080.jsonl 2>/dev/null | wc -l); echo "failed (g3080): $nf; prep failed: $(cat logs/prep_failed.jsonl 2>/dev/null | wc -l)"
df -h /media/daikso/Tony | tail -1; du -sh stage 2>/dev/null
