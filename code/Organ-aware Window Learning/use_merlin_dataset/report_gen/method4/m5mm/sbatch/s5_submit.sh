#!/bin/bash
# Full-scale S5 chain (a -> b -> c).  NOT run automatically; user decides.  Requires: DONE_s4 x40, feat5/manifest.csv (20,364 rows), feat5/measure_trval.csv.
set -e
M5=${M5:-/mnt/home/tony.tu/Tony/merlin_m4}; cd $M5/code/m5mm
module load slurm/slurm/26.05 2>/dev/null || true
A=$(sbatch --parsable --array=0-39%8 --export=ALL,STAGE=a s5.sbatch)
B=$(sbatch --parsable --dependency=afterok:$A --export=ALL,STAGE=b -c 16 --mem=96G s5.sbatch)
C=$(sbatch --parsable --dependency=afterok:$B --export=ALL,STAGE=c -c 2 --mem=16G s5.sbatch)
echo "s5a=$A s5b=$B s5c=$C"
