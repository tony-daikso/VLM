#!/bin/bash
#SBATCH -p p01
#SBATCH --exclude=cnode2-001,cnode2-016
#SBATCH -c 16
#SBATCH --mem=120G
#SBATCH -t 240
#SBATCH -J m2_refit
#SBATCH -o /mnt/home/tony.tu/Tony/merlin_m4/lab26_thin_best/logs/m2refit_t16_%A_%a.out
# usage: sbatch --array=0-24 m2_refit.sbatch   (method 2, thin, no fracture)
source /mnt/home/tony.tu/Tony/merlin_m4/env/m5_activate.sh
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=${OMPN:-16}
ARMS=(hepatic_steatosis appendicitis osteo_hu hydronephrosis free_air bowel_obstruction abdominal_aortic_aneurysm biliary_ductal_dilation ascites atherosclerosis splenomegaly gallstones surgically_absent_gallbladder hepatomegaly pancreatic_atrophy renal_cyst submucosal_edema pleural_effusion atelectasis cardiomegaly coronary_artery_calcification aortic_valve_calcification prostate_enlargement hiatal_hernia generalized_edema)
A=${ARMS[$SLURM_ARRAY_TASK_ID]}
echo "ARM=$A node=$(hostname) start=$(date +%s)"
python /mnt/home/tony.tu/Tony/merlin_m4/lab26_thin_best/code/m2_refit_save.py --arm $A --nj ${NJ:-1} "$@"
rc=$?
echo "RC=$rc end=$(date +%s)"
exit $rc
