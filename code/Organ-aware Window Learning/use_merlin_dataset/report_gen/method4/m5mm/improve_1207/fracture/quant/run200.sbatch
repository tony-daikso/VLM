#!/bin/bash
#SBATCH -J qfeat200
#SBATCH -p p01
#SBATCH -x cnode2-001
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -o /mnt/home/tony.tu/Tony/merlin_m4/fracture_improve/quant/slurm_200_%j.out
source /mnt/home/tony.tu/Tony/merlin_m4/env/m5/bin/activate
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 NP=8 M5=/mnt/home/tony.tu/Tony/merlin_m4
python /mnt/home/tony.tu/Tony/merlin_m4/fracture_improve/quant/quant_feats.py /mnt/home/tony.tu/Tony/merlin_m4/fracture_improve/quant/ids200.txt /mnt/home/tony.tu/Tony/merlin_m4/fracture_improve/quant/feats200.csv && python /mnt/home/tony.tu/Tony/merlin_m4/fracture_improve/quant/auc.py /mnt/home/tony.tu/Tony/merlin_m4/fracture_improve/quant/feats200.csv > /mnt/home/tony.tu/Tony/merlin_m4/fracture_improve/quant/auc200.txt
