#!/bin/bash
#SBATCH -J d5_thin
#SBATCH -A MST113181
#SBATCH -p normal2,normal
#SBATCH --gres=gpu:4
#SBATCH -c 48
#SBATCH -t 01:30:00
#SBATCH -o /work/james128333/Tony/det5mm/logs/slurm_%j.out
# step 1: thin-slice Dataset913 answers for batch1_5k (5,000) + eval1k (1,000) + dev (2,384); resumable (rerun = continue)
# resampling on the GPU inside the prep workers (D5_GPU_PP=1): GPU-bound (~1 s/case/GPU), CPU need ~2 s/case < 12 cores/GPU
source /work/james128333/Tony/det5mm/src/env.sh
gpu_log_start
nvidia-smi --query-gpu=name,memory.total --format=csv
for g in 0 1 2 3; do awk -v g=$g 'NR % 4 == g' $D/lists/thin_ids_all.txt > $D/lists/thin_shard$g.txt; done
date
for g in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=$g D5_GPU_PP=1 $PY $D/src/s1_thin.py --ids-file $D/lists/thin_shard$g.txt --out labels15 --tag thin_g$g \
    --workers 8 --post-workers 3 > $D/logs/thin_g$g.log 2>&1 &
  PIDS="$PIDS $!"
done
wait $PIDS   # only the workers (a bare wait would also wait for the nvidia-smi logger -> job idles until the time limit)
date
ls $D/labels15 | grep -c 'npz$'
gpu_log_end "薄切片答案 8,384 例（GPU 重取樣）"
echo ALLDONE
