#!/bin/bash
# S2 CPU worker W for the GPU-member jobs (shared mkdir locks with run_gpu.sh; whoever is free first takes a job)
cd ~/Tony/s2; PY=~/Tony/venv/bin/python; W=$1; mkdir -p locks
log(){ echo "$(date "+%m-%d %H:%M") cpu$W $*" >> logs/s2_queue.log; }
E="env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4"
for job in L LJ J_add; do
  mkdir locks/$job 2>/dev/null || continue
  log "start $job (cpu)"
  case $job in
    J_add) $E $PY src/vert15_full.py --stage full --out data/merlin/v15 --cfgs add --hp-json data/merlin/hp_add.json --seeds 0 1 2 3 4 5 6 7 8 9 \
             --full-out out/J_add --cg-matrix data/cg/v15/v15_matrix.npz --device cpu --threads 4 >> logs/J_add.log 2>&1;;
    L)     $E $PY src/rib15_full.py --stage full --out data/merlin --variants L_repl+rl03+lrc --seeds 0 1 2 3 4 --full-out out/L \
             --cg-matrix data/cg/l_matrix.npz --device cpu --threads 4 >> logs/L.log 2>&1;;
    LJ)    $E $PY src/rib15_full.py --stage full --out data/merlin --variants Jadd --seeds 0 1 2 3 4 --full-out out/LJ \
             --cg-matrix data/cg/l_matrix.npz --device cpu --threads 4 >> logs/LJ.log 2>&1;;
  esac
  rc=$?; log "end $job rc=$rc"; [ $rc -ne 0 ] && rmdir locks/$job
done
log "LANE_DONE"
