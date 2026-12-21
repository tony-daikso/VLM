#!/bin/bash
#SBATCH -p p01
#SBATCH --exclude=cnode2-001,cnode2-016
#SBATCH -c 16
#SBATCH --mem=90G
#SBATCH -t 240
#SBATCH -J l26m2
#SBATCH -o /mnt/home/tony.tu/Tony/merlin_m4/lab26_5mm/logs/l26m2_%A_%a.out
# method-2 refit+save then inference-from-weights verify.  usage: sbatch --array=0-25 m2.sbatch
source /mnt/home/tony.tu/Tony/merlin_m4/env/m5_activate.sh
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=16
ARMS=(hepatomegaly pancreatic_atrophy renal_cyst submucosal_edema pleural_effusion atelectasis cardiomegaly coronary_artery_calcification aortic_valve_calcification prostate_enlargement hiatal_hernia generalized_edema hepatic_steatosis surgically_absent_gallbladder splenomegaly hydronephrosis abdominal_aortic_aneurysm atherosclerosis osteopenia bowel_obstruction appendicitis ascites free_air gallstones biliary_ductal_dilation osteo_hu)
A=${ARMS[$SLURM_ARRAY_TASK_ID]}; C=/mnt/home/tony.tu/Tony/merlin_m4/lab26_5mm/code
echo "ARM=$A node=$(hostname) start=$(date +%s)"
python $C/m2_refit_save.py --arm $A && python $C/m2_infer.py --arm $A --split val --verify
rc=$?; echo "RC=$rc end=$(date +%s)"; exit $rc
