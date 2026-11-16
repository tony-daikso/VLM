#!/bin/bash
# S2: J_add / L / LJ full-train refits on GPU0 (original device = cuda) -> out_gpu/<member>
cd ~/Tony/s2; PY=~/Tony/venv/bin/python
log(){ echo "$(date "+%m-%d %H:%M") gpu0 $*" >> logs/s2_queue.log; }
grep -q "gpu0 QUEUE_DONE" ~/Tony/logs/queue.log || { log "gpu0 not free"; exit 1; }
E="env CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=3"
log "start J_add (gpu)"; $E $PY src/vert15_full.py --stage full --out data/merlin/v15 --cfgs add --hp-json data/merlin/hp_add.json --seeds 0 1 2 3 4 5 6 7 8 9 \
  --full-out out_gpu/J_add --cg-matrix data/cg/v15/v15_matrix.npz --device cuda --threads 3 >> logs/J_add_gpu.log 2>&1; log "end J_add rc=$?"
log "start L (gpu)"; $E $PY src/rib15_full.py --stage full --out data/merlin --variants L_repl+rl03+lrc --seeds 0 1 2 3 4 --full-out out_gpu/L \
  --cg-matrix data/cg/l_matrix.npz --device cuda --threads 3 >> logs/L_gpu.log 2>&1; log "end L rc=$?"
log "start LJ (gpu)"; $E $PY src/rib15_full.py --stage full --out data/merlin --variants Jadd --seeds 0 1 2 3 4 --full-out out_gpu/LJ \
  --cg-matrix data/cg/l_matrix.npz --device cuda --threads 3 >> logs/LJ_gpu.log 2>&1; log "end LJ rc=$?"
log "start repro_J (gpu)"; $E $PY src/vert15_full.py --stage repro0 --out data/merlin/v15 --cfgs add --hp-json data/merlin/hp_add.json --device cuda --threads 3 >> logs/repro0_J_gpu.log 2>&1
$E $PY src/rib15_full.py --stage repro0 --out data/merlin --variants Jadd --device cuda --threads 3 >> logs/repro0_LJ_gpu.log 2>&1
log "GPU_REFIT_DONE"
