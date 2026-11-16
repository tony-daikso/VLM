#!/bin/bash
# S2 CPU lanes (rented box): expI full-train refits (CPU, as the original) + Exp O U heads. Resumable (per-seed outputs skipped).
# usage: run_cpu.sh LANE   (A | B | U)
cd ~/Tony/s2; PY=~/Tony/venv/bin/python; L=$1
log(){ echo "$(date "+%m-%d %H:%M") cpu$L $*" >> logs/s2_queue.log; }
expI(){ log "start expI $1"; OMP_NUM_THREADS=3 $PY src/bone_expI_full.py --variant $1 --full --seed-offs ${@:2} --outdir out/expI_$1 \
        --cg-base data/cg/bones --threads 3 >> logs/expI_$1.log 2>&1; log "end expI $1 rc=$?"; }
case $L in
  A) expI hn_b2 0 1; expI age_full 0 1; expI hn_m3 0
     log "start repro0 hn_b2"; OMP_NUM_THREADS=3 $PY src/bone_expI_full.py --variant hn_b2 --repro0 --threads 3 >> logs/repro0_expI_hn_b2.log 2>&1; log "end repro0 hn_b2 rc=$?";;
  B) expI lv1 0 1; expI r18 0 1;;
  U) for c in frp frpp; do
       v=U_org; [ $c = frpp ] && v=U,U_org
       log "start U $c"; NT=4 OMP_NUM_THREADS=4 MW_SRC=src $PY src/no_probe_full.py $c data/u/$c/emb data/u/$c/main.npz data/u/$c/labels.csv \
         out/U_$c --variants $v --device cpu >> logs/U_$c.log 2>&1; log "end U $c rc=$?"
     done;;
esac
log "LANE_DONE"
