#!/bin/bash
#SBATCH -J d117_ext
#SBATCH -A MST113181
#SBATCH -p normal
#SBATCH --gres=gpu:1
#SBATCH -c 12
#SBATCH -t 03:00:00
#SBATCH -o /work/u3254574/Tony/d117_5mm_ft/logs/slurm_%j.out
# ae5_extract.py (unchanged, AE_MODE=5mm assertion) with MODEL=ft (fine-tuned, model_ft/) or MODEL=orig (Dataset117 as is)
# on SET=pilot (stage5, 3,567) or SET=qc (qc/stage5, 150 held-out).  usage: sbatch --export=ALL,MODEL=ft,SET=qc extract.sbatch
source /work/u3254574/Tony/d117_5mm_ft/src/env.sh
cd $D
gpu_log_start
nvidia-smi --query-gpu=name,memory.total --format=csv
$PY -c "import torch;x=torch.randn(1,1,32,32,32,device='cuda');w=torch.randn(4,1,3,3,3,device='cuda');print('cudnn ok',torch.backends.cudnn.version(),torch.nn.functional.conv3d(x,w).shape)" || { gpu_log_end "環境檢查失敗"; exit 1; }
if [ "$MODEL" = ft ]; then export AE_TASK=$D/model_ft/Dataset117_ft5mm/nnUNetTrainerSkeletonRecall__nnUNetPlans__3d_fullres; else export AE_TASK=$TASK117; fi
export AE_SPLIT=$D/lists/split_traindev.csv AE_MODE=5mm
# compact stage_c (5.0 mm slabs + 5 mm-TS lobes only are read by the loader; the thin crop in QC/ft files is never touched)
export AE_DIR=$D AE_STAGE=stage_c
if [ "$SET" = qc ]; then
  export AE_EMB=emb5_qc_$MODEL AE_SEG=seg5_qc_$MODEL; IDS=$D/lists/ids_qc.txt
else
  export AE_EMB=emb5_$MODEL AE_SEG=seg5_$MODEL; IDS=$D/lists/ids_pilot.txt
fi
date; $PY src/ae5_extract.py --ids-file $IDS --tag ${SET}_$MODEL ${STREAM:+--stream --max-idle 1500}; RC=$?; date
gpu_log_end "ae5_extract $SET model=$MODEL rc=$RC"
echo ALLDONE
