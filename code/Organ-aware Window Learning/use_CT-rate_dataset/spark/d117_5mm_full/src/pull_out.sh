#!/bin/bash
# d117_5mm_full (Spark): every 20 min copy finished nano5 outputs (out/{emb5,emb5x,seg5,quant5,aux5,pwall5,logs}) -> Spark nano_out/
# (1 session over cm-nano5b2, tmp files excluded) -> CT-rate d117_5mm_full/out_nano/ (LAN). Staging kept until the end (rsync quick check).
# Stops when nano_out/FINAL exists (one last pass after it) or STOP_pull_out.
F=$HOME/Desktop/Tony/d117_5mm_full; S=$F/nano_out
N="ssh -o BatchMode=yes -o ControlPath=$HOME/.ssh/cm-nano5b2 -o ServerAliveInterval=30"
R=/work/u3254574/Tony/d117_5mm_full/out
CT=daikso@192.168.0.189:/media/daikso/Tony/CT-rate/owl18/d117_5mm_full/out_nano
mkdir -p $S
while true; do
  [ -e $F/STOP_pull_out ] && break
  last=0; [ -e $S/FINAL ] && last=1
  ok=1
  for d in emb5 emb5x seg5 quant5 aux5 pwall5 logs; do
    rsync -a --exclude '*.tmp' --exclude '*.tmp.npz' -e "$N" nano5b:$R/$d $S/ 2>>$F/logs/pull_out_err.log || ok=0
  done
  rsync -a --exclude FINAL -e "ssh -o BatchMode=yes" $S/ $CT/ 2>>$F/logs/pull_out_err.log || ok=0
  echo "$(date '+%F %T') pass ok=$ok emb5x=$(ls $S/emb5x | wc -l) quant5=$(ls $S/quant5 | wc -l)"
  [ $last -eq 1 ] && [ $ok -eq 1 ] && { echo PULL_OUT_DONE; break; }
  for i in $(seq 1 40); do [ -e $S/FINAL ] && [ $last -eq 0 ] && break; [ -e $F/STOP_pull_out ] && break; sleep 30; done
done
