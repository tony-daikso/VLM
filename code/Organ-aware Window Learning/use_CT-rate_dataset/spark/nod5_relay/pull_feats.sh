#!/bin/bash
# nod5 C group: nano5b feats/<tag> -> CT-rate nod5/feats/<tag> (streamed through Spark, nothing staged here)
# usage (on Spark): bash ~/Desktop/Tony/nod5_relay/pull_feats.sh d913_c5   |   ... det5v2_c5
set -e
T=$1; [ -n "$T" ] || { echo "usage: pull_feats.sh <tag>"; exit 2; }
ssh -O check nano5b
CT=daikso@192.168.0.189
ssh $CT "mkdir -p /media/daikso/Tony/CT-rate/owl18/nod5/feats"
ssh -o BatchMode=yes -o ControlMaster=no -S $HOME/.ssh/cm-u3254574@nano5.nchc.org.tw:22 -o HostName=127.0.0.1 -o Port=9 -o ConnectTimeout=3 nano5b "cd /work/u3254574/Tony/nod5/feats && tar -cf - --exclude=\"*.tmp.npz\" $T/cases $T/logs" | ssh $CT "tar -C /media/daikso/Tony/CT-rate/owl18/nod5/feats -xf -"
ssh $CT "ls /media/daikso/Tony/CT-rate/owl18/nod5/feats/$T/cases | grep -c npz"
echo PULL_DONE $T
