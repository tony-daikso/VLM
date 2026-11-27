#!/bin/bash
#SBATCH -J d117_postft
#SBATCH -A MST113181
#SBATCH -p normal
#SBATCH --gres=gpu:1
#SBATCH -c 12
#SBATCH -t 03:30:00
#SBATCH -o /work/u3254574/Tony/d117_5mm_ft/logs/slurm_%j.out
# after the fine-tune: export the final weights as a TS-style Dataset117 folder, then ae5_extract with the FINE-TUNED model on
# (1) the 150 held-out QC volumes and (2) the 3,567 pilot volumes (stream until logs/TRANSFER_DONE). 5 mm stage_c input only.
source /work/u3254574/Tony/d117_5mm_ft/src/env.sh
cd $D
gpu_log_start
nvidia-smi --query-gpu=name,memory.total --format=csv
$PY -c "import torch;x=torch.randn(1,1,32,32,32,device='cuda');w=torch.randn(4,1,3,3,3,device='cuda');print('cudnn ok',torch.backends.cudnn.version(),torch.nn.functional.conv3d(x,w).shape)" || { gpu_log_end "環境檢查失敗"; exit 1; }
$PY src/d117_export.py --which final || { gpu_log_end "export failed"; exit 1; }
export AE_TASK=$D/model_ft/Dataset117_ft5mm/nnUNetTrainerSkeletonRecall__nnUNetPlans__3d_fullres
export AE_SPLIT=$D/lists/split_traindev.csv AE_MODE=5mm AE_DIR=$D AE_STAGE=stage_c
date; AE_EMB=emb5_qc_ft AE_SEG=seg5_qc_ft $PY src/ae5_extract.py --ids-file $D/lists/ids_qc.txt --tag qc_ft; R1=$?
date; AE_EMB=emb5_ft AE_SEG=seg5_ft $PY src/ae5_extract.py --ids-file $D/lists/ids_pilot.txt --tag pilot_ft --stream --max-idle 1800; R2=$?; date
gpu_log_end "export＋QC/pilot 萃取（微調模型）rc=$R1/$R2"
echo ALLDONE
