#!/bin/bash
# S2 GPU lane G: waits for "gpuG QUEUE_DONE" of the owner's queue, then takes jobs (mkdir lock = one lane per job).
cd ~/Tony/s2; PY=~/Tony/venv/bin/python; G=$1
log(){ echo "$(date "+%m-%d %H:%M") gpu$G $*" >> logs/s2_queue.log; }
log "waiting for gpu$G QUEUE_DONE"
until grep -q "gpu$G QUEUE_DONE" ~/Tony/logs/queue.log; do sleep 60; done
log "QUEUE_DONE seen; starting"
mkdir -p locks
E="env CUDA_VISIBLE_DEVICES=$G OMP_NUM_THREADS=3"
for job in U_frpp U_frp repro_Lg; do
  mkdir locks/$job 2>/dev/null || continue
  log "start $job"
  case $job in
    U_frp|U_frpp) c=${job#U_}; v=U_org; [ $c = frpp ] && v=U,U_org
             $E NT=3 MW_SRC=src $PY src/no_probe_full.py $c data/u/$c/emb data/u/$c/main.npz data/u/$c/labels.csv out/U_$c \
             --variants $v --device cuda --vram-gb 8 >> logs/U_${c}_gpu.log 2>&1;;
    J_add) $E $PY src/vert15_full.py --stage full --out data/merlin/v15 --cfgs add --hp-json data/merlin/hp_add.json --seeds 0 1 2 3 4 5 6 7 8 9 \
             --full-out out/J_add --cg-matrix data/cg/v15/v15_matrix.npz --device cuda --threads 3 >> logs/J_add.log 2>&1;;
    L)     $E $PY src/rib15_full.py --stage full --out data/merlin --variants L_repl+rl03+lrc --seeds 0 1 2 3 4 --full-out out/L \
             --cg-matrix data/cg/l_matrix.npz --device cuda --threads 3 >> logs/L.log 2>&1;;
    LJ)    $E $PY src/rib15_full.py --stage full --out data/merlin --variants Jadd --seeds 0 1 2 3 4 --full-out out/LJ \
             --cg-matrix data/cg/l_matrix.npz --device cuda --threads 3 >> logs/LJ.log 2>&1;;
    repro_J) $E $PY src/vert15_full.py --stage repro0 --out data/merlin/v15 --cfgs add --hp-json data/merlin/hp_add.json --device cuda --threads 3 >> logs/repro0_J.log 2>&1;;
    repro_Lg) $E $PY src/rib15_full.py --stage repro0 --out data/merlin --variants L_repl+rl03+lrc --device cuda --threads 3 >> logs/repro0_L_gpu.log 2>&1;;
  esac
  rc=$?; log "end $job rc=$rc"; [ $rc -ne 0 ] && rmdir locks/$job
done
log "LANE_DONE"
