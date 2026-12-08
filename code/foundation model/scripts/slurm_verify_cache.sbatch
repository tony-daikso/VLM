#!/bin/bash
#SBATCH --job-name=fm_verify
#SBATCH --partition=p01
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=00:40:00
#SBATCH --output=/mnt/shared/p01/Tony/foundation_model/_runs/slurm_%x_%j.log
BASE=/mnt/shared/p01/Tony/foundation_model
cd $BASE
export PYTHONPATH=$BASE:$BASE/_pylib OMP_NUM_THREADS=1
PY=/mnt/shared/p01/Tony/envs/ctft/bin/python
$PY scripts/verify_cache.py --cache-root /mnt/shared/p01/Tony/fm_cache --per-dataset 12 --out $BASE/_runs/cache_verify.json
echo "--- failed source diagnosis"
for f in /mnt/shared/p01/Tony/CancerVerse/images/CV_00000989/ct.nii.gz /mnt/shared/p01/Tony/CancerVerse/images/CV_00001641/ct.nii.gz /mnt/shared/p01/Tony/CancerVerse/images/CV_00004290/ct.nii.gz /mnt/shared/p01/Tony/CancerVerse/images/CV_00005128/ct.nii.gz; do
  ls -l $f; gzip -t $f 2>&1 | head -2; echo "gzip rc=$?"
done
unzip -t /mnt/shared/p01/Tony/public_ct/TotalSegmentator_v1/Totalsegmentator_dataset.zip Totalsegmentator_dataset/s0864/ct.nii.gz 2>&1 | tail -3
