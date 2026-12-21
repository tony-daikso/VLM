#!/bin/bash
#SBATCH -p p01
#SBATCH --exclude=cnode2-001,cnode2-016
#SBATCH -c 32
#SBATCH --mem=120G
#SBATCH -t 240
#SBATCH -J m2fxE
#SBATCH -o /mnt/home/tony.tu/Tony/merlin_m4/lab26_5mm/logs/m2fxE_%A_%a.out
# array 0 = 5mm, 1 = thin; OMP=3 like original lab26 fracture runs -> bit-exact S5 LR
source /mnt/home/tony.tu/Tony/merlin_m4/env/m5_activate.sh
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3
S=(5mm thin); D=(lab26_5mm lab26_thin_best); i=$SLURM_ARRAY_TASK_ID
M=/mnt/home/tony.tu/Tony/merlin_m4/${D[$i]}
echo "SETTING=${S[$i]} node=$(hostname) start=$(date +%s)"
/usr/bin/time -v python $M/code/m2_fx_refit_save.py --setting ${S[$i]} --nj 16 --out $M/models_m2/fracture_exact
rc=$?; echo "RC=$rc end=$(date +%s)"; exit $rc
