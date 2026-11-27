#!/bin/bash
# nod5 C group: REAL downstream run on CT-rate after both feature sets are pulled to nod5/feats/<tag>/cases.
# usage: N5_MD5_NEW=<md5 of B group's checkpoint_final.pth> bash run_real.sh oof      (fit 6 bases + final stack, train OOF tables)
#        N5_MD5_NEW=<...> bash run_real.sh dev                                           (dev ONCE; refuses a 2nd time)
# GPU: the 3080 only when no other process uses it (checked at start), otherwise CPU (slower MIL / GPU-LR).
set -e
ST=${1:?oof or dev}
[ -n "$N5_MD5_NEW" ] || { echo "set N5_MD5_NEW"; exit 2; }
cd /media/daikso/Tony/CT-rate/owl18/nod5/src
P=/home/daikso/miniconda3/envs/radar/bin/python
export PYTHONDONTWRITEBYTECODE=1 N5_DRYRUN=0
unset N5_FEATS N5_CLS
if [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; then export CUDA_VISIBLE_DEVICES=""; echo "3080 in use by another process -> CPU"; fi
mkdir -p ../cls/logs
$P n5_final.py $ST 2>&1 | tee ../cls/logs/n5_final_${ST}_$(date +%m%d_%H%M).log
