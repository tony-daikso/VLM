#!/bin/bash
# pull 5 mm bx full-lung patches+meta (CT-rate half) to Spark (read-only copies); default IO priority, no nice
R="ionice -c2 -n4 rsync"
S=daikso@192.168.0.189:/media/daikso/Tony/CT-rate/owl18
cd ~/Desktop/Tony/lung_opacity_5mm/E_MIL
rsync -a --rsync-path="$R" $S/bronchiectasis_mil5/work/meta work/bx_ct/ && echo meta_done $(date)
rsync -a --rsync-path="$R" $S/bronchiectasis_mil5/work/patches work/bx_ct/ && echo patches_done $(date)
