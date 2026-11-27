#!/bin/bash
# Spark: pull pilot outputs (seg5_<m>, emb5_<m>) from nano5 every 3 min (download direction), forward emb5_<m> to CT-rate,
# and run ae5_quant (--wait) on the 5 mm segmentations. usage: d117_pull_out.sh <m: ft|orig>
M=$1
R=$HOME/Desktop/Tony/d117_5mm_ft
N=/work/u3254574/Tony/d117_5mm_ft
SSH="ssh -o BatchMode=yes -o ControlPath=$HOME/.ssh/cm-nano5b2"
Q=$R/pq_$M
mkdir -p $Q/seg5 $Q/logs $R/emb5_$M
[ -e $Q/stage5 ] || ln -s $R/stage_c $Q/stage5
AE_ROOT=$Q nohup $HOME/Desktop/Tony/radar_env/bin/python $R/src/ae5_quant.py --variant 5mm --ids-file $R/lists/ids_pilot.txt --workers 6 --wait > $R/logs/quant_pilot_$M.log 2>&1 &
while :; do
  rsync -a --exclude='*.tmp' -e "$SSH" nano5b:$N/seg5_$M/ $Q/seg5/
  rsync -a --exclude='*.tmp.npz' -e "$SSH" nano5b:$N/emb5_$M/ $R/emb5_$M/
  rsync -a --exclude='*.tmp.npz' -e "ssh -o BatchMode=yes" $R/emb5_$M/ daikso@192.168.0.189:/media/daikso/Tony/CT-rate/owl18/d117_5mm_ft/emb5_$M/
  ns=$(ls $Q/seg5 | grep -c 'b2$'); ne=$(ls $R/emb5_$M | grep -c 'npz$')
  echo "[$(date '+%F %T')] $M seg $ns emb $ne"
  if [ $ns -ge 3567 ] && [ $ne -ge 3567 ]; then touch $Q/logs/SEG_DONE_5mm; echo DONE; break; fi
  sleep 180
done
