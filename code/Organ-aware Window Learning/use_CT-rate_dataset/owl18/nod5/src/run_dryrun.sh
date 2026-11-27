#!/bin/bash
# nod5 C group: downstream dry run on fake features (train rows only; pseudo-dev from train; real dev never used)
# GPU: the 3080 only when no other process uses it, otherwise CPU.
set -e
cd /media/daikso/Tony/CT-rate/owl18/nod5/src
P=/home/daikso/miniconda3/envs/radar/bin/python
export N5_DRYRUN=1 N5_DRY_NTRAIN=${N5_DRY_NTRAIN:-3000} N5_DRY_NPDEV=${N5_DRY_NPDEV:-500} PYTHONDONTWRITEBYTECODE=1
if [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; then export CUDA_VISIBLE_DEVICES=""; echo "3080 busy -> CPU"; fi
L=/media/daikso/Tony/CT-rate/owl18/nod5/c_smoke
rm -rf /media/daikso/Tony/CT-rate/owl18/nod5/cls_dryrun $L/fake_feats
$P n5_fake_feats.py
$P n5_cls.py --labels v3
echo "== rerun (must hit the fingerprinted caches)"; $P n5_cls.py --labels v3 2>&1 | grep -E "cache hit|done" | head
$P n5_final.py oof
$P n5_final.py dev
echo "== dev twice (must refuse)"; $P n5_final.py dev 2>&1 | tail -1 || true
echo "== tamper test: a fake file with a wrong checkpoint md5 must be refused"
N5_MD5_NEW=0000 $P n5_cls.py --labels v3 2>&1 | grep -m1 -E "AssertionError|prov ckpt" || true
echo DRYRUN_ALLDONE
